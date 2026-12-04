#pragma once

namespace kosmic::core::lattice {

/// Where degrees of freedom live on a lattice.
///
/// SITE : nodes.
/// LINK : edges x -> x + e_axis; position = midpoint. Indexed as site * d + axis.
/// CELL : d-cubes; position = centre. Indexed by the cube's lower-corner site.
enum class LatticePlacement { SITE, LINK, CELL };

} // namespace kosmic::core::lattice
