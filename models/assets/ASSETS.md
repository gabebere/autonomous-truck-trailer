# Visual meshes

Innerscene released the three source models under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The repository ships the adapted OBJ meshes.

| Source | Use in MuJoCo |
| --- | --- |
| [Cab-over 4×2 semi tractor](https://www.innerscene.com/tools/library/3d-parts/semi-tractor-cab-over-4x2-e9aaac8c) | Cab, frame, trim, and wheel meshes. Split the wheels by axle and side. Attach each wheel to its own spin joint. The front pair also follows the steering joints. |
| [40 ft high-cube shipping container](https://www.innerscene.com/tools/library/3d-parts/40-ft-high-cube-shipping-container-9b2cd618) | Cargo and yard container meshes. Fit each to the existing collision envelope. |
| [Semi tractor and box trailer](https://www.innerscene.com/tools/library/3d-parts/semi-tractor-and-box-trailer-bc0bdac8) | Trailer chassis mesh. Use the chassis alone. Mount two wheels from the cab-over's front-wheel meshes on the single passive axle. |

The conversion changes the axes to x forward, y left, z up. It fits the meshes to the existing bodies and sets colors in MJCF. Collision geometry, mass properties, and joint locations come from the MJCF. The visual meshes carry no contact geometry. The graphics hide collision groups 3 and 4 by default. LiDAR still measures the yard container collision shapes in group 4.

The trailer axle is 8.0 m behind the hitch. Its two wheels spin freely. This configuration uses the existing simulation mass and inertia assumptions. The source meshes supply the vehicle's appearance.
