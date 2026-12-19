#pragma once

#include <Kodat/Hdf5/KodatFile.h>
#include <Kodat/Schema/FieldInfo.h>
#include <Kodat/Schema/MetadataTree.h>

#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Serialization/CheckpointPayload.h>
#include <Kosmic/Serialization/FieldExport.h>
#include <Kosmic/Serialization/MetadataTree.h>
#include <Kosmic/Stage/Recorder.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
#include <variant>

namespace kodat::adapters::kosmic_core {

/// Converts a Kosmic Core MetadataTree into a Kodat Schema MetadataTree.
inline schema::MetadataTree toKodatMetadata(const kosmic::core::serialization::MetadataTree& src) {
  schema::MetadataTree out;
  for (const auto& [key, val] : src.entries()) {
    std::visit([&](const auto& v) { out.set(key, v); }, val);
  }
  return out;
}

/// Converts a Kosmic Core FieldInfo into a Kodat Schema FieldInfo.
inline schema::FieldInfo toKodatFieldInfo(const kosmic::core::serialization::FieldInfo& src) {
  schema::FieldInfo out;
  out.sector = src.sector;
  out.field = src.field;
  out.placement = static_cast<schema::Placement>(static_cast<std::uint8_t>(src.placement));
  out.type = schema::TypeDescriptor{
      static_cast<schema::ScalarKind>(static_cast<std::uint8_t>(src.type.kind)),
      src.type.bits,
      src.type.components,
      src.type.name,
  };
  out.globalExtents = src.globalExtents;
  out.globalBegin = src.globalBegin;
  out.extents = src.extents;
  out.valuesPerSite = src.valuesPerSite;
  return out;
}

/// Stage recorder implementing kosmic::core::stage::Recorder and CheckpointRecorder.
/// Persists snapshots (clock metadata + owned field datasets) at `snapshotEvery` steps
/// and transactional checkpoints on demand.
template <unsigned D = 3>
class KodatRecorder {
public:
  KodatRecorder(hdf5::KodatFile& file, std::string stagePath, std::uint64_t snapshotEvery = 10,
                int compressionLevel = 4)
      : file_(file),
        stagePath_(std::move(stagePath)),
        snapshotEvery_(snapshotEvery),
        compressionLevel_(compressionLevel) {}

  KodatRecorder(hdf5::KodatFile& file, std::string stagePath, unsigned stageIndex,
                std::string stageName,
                const kosmic::core::lattice::DecompositionMetadata<D>& decompMeta,
                std::uint64_t snapshotEvery = 10, int compressionLevel = 4)
      : file_(file),
        stagePath_(std::move(stagePath)),
        snapshotEvery_(snapshotEvery),
        compressionLevel_(compressionLevel) {
    schema::MetadataTree stageMeta;
    stageMeta.set("kosmic.core/stage/index", static_cast<std::int64_t>(stageIndex));
    stageMeta.set("kosmic.core/stage/name", stageName);
    stageMeta.merge(toKodatMetadata(kosmic::core::serialization::decompositionMetadata(decompMeta)),
                    "kosmic.core/decomposition");
    file_.writeMetadata(stagePath_ + "/metadata", stageMeta);
  }

  template <typename Config>
  bool willRecord(const Config& config) const noexcept {
    return snapshotEvery_ > 0 && (config.clock.step % snapshotEvery_ == 0);
  }

  template <typename Context, typename Config>
  void record(Context& /*ctx*/, const Config& config) {
    if (snapshotEvery_ > 0 && config.clock.step % snapshotEvery_ == 0) {
      writeSnapshot(config, formatStep(config.clock.step));
      lastRecordedStep_ = config.clock.step;
    }
  }

  template <typename Context, typename Config>
  void recordFinal(Context& /*ctx*/, const Config& config) {
    if (!lastRecordedStep_ || *lastRecordedStep_ != config.clock.step) {
      writeSnapshot(config, formatStep(config.clock.step));
      lastRecordedStep_ = config.clock.step;
    }
    file_.flush();
  }

  template <typename Context, typename Config>
  void checkpoint(Context& /*ctx*/, const Config& config) {
    const std::string ckptId = "ckpt_" + formatStep(config.clock.step);
    const std::string staging = stagePath_ + "/checkpoints/.staging/" + ckptId;
    schema::MetadataTree meta;
    meta.set("kosmic.core/record_version", schema::kRecordVersion);
    meta.set("kosmic.core/clock/t", config.clock.t);
    meta.set("kosmic.core/clock/dt", config.clock.dt);
    meta.set("kosmic.core/clock/a", config.clock.a);
    meta.set("kosmic.core/clock/aDot", config.clock.aDot);
    meta.set("kosmic.core/clock/step", config.clock.step);
    file_.writeMetadata(staging + "/metadata", meta);
    writeFields(config, staging + "/fields");
    file_.commitCheckpoint(stagePath_, ckptId);
  }

private:
  static std::string formatStep(std::uint64_t step) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "step_%06llu", static_cast<unsigned long long>(step));
    return std::string(buf);
  }

  template <typename Config>
  void writeFields(const Config& config, const std::string& fieldsGroupPath) {
    kosmic::core::serialization::exportFields(
        config, [&](const kosmic::core::serialization::FieldInfo& info,
                    std::span<const std::byte> bytes) {
          file_.writeFieldDataset(fieldsGroupPath, toKodatFieldInfo(info), bytes,
                                  compressionLevel_);
        });
  }

  template <typename Config>
  void writeSnapshot(const Config& config, const std::string& label) {
    const std::string base = stagePath_ + "/snapshots/" + label;
    schema::MetadataTree meta;
    meta.set("kosmic.core/clock/t", config.clock.t);
    meta.set("kosmic.core/clock/dt", config.clock.dt);
    meta.set("kosmic.core/clock/a", config.clock.a);
    meta.set("kosmic.core/clock/aDot", config.clock.aDot);
    meta.set("kosmic.core/clock/step", config.clock.step);
    file_.writeMetadata(base + "/metadata", meta);
    writeFields(config, base + "/fields");
  }

  hdf5::KodatFile& file_;
  std::string stagePath_;
  std::uint64_t snapshotEvery_ = 10;
  int compressionLevel_ = 4;
  std::optional<std::uint64_t> lastRecordedStep_;
};

KodatRecorder(hdf5::KodatFile&, std::string, std::uint64_t = 10, int = 4) -> KodatRecorder<3>;

}  // namespace kodat::adapters::kosmic_core
