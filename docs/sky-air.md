# The sky's air and clouds: optional settings

Six switches, a tint and a sun for the clouds, for scenes that see far or reflect the sky. All are
off by default, and a game that sets none of them is drawn as before. The TypeScript names are exported from `bloom/core` and
the package root; each returns `false` where it was not applied (the watch, or a sun for the clouds
without a direction or with a value that is not a finite number).

| Setting | For | Needs | Cost when on |
|---|---|---|---|
| `setTaaFarMatch(on)` | a horizon more than 10 km away that stands as a staircase | TAA, a perspective camera | none |
| `setMaterialEnvProcedural(on)` | custom materials that reflect a flat grey under the procedural sky | `setProceduralSky` | none |
| `setEnvCloudBlend(on)` | reflected clouds that jump every 16 (low quality: 32) frames | `setVolumetricClouds`, `setProceduralSky` | ten small passes a frame, 0.8 MB |
| `setCloudAerialPerspective(on)` | far clouds that stand white before a hazy horizon | `setVolumetricClouds`, `setProceduralSky` | one texture read a cloud pixel |
| `setAerialFar(on)` | a hard line between far sea or land and the sky, seen from high up | `setProceduralSky` | none |
| `setVolumetricCloudAmbientTint(r, g, b)` | the colour of the clouds' shaded sides; 0 to 4 each, 1 is no tint | `setVolumetricClouds` | none |
| `setVolumetricCloudDepthHistory(on)` | thin clouds before the ground or sea that come apart in squares | `setVolumetricClouds` | none |
| `setVolumetricCloudSun(dx, dy, dz, r, g, b, intensity)` | clouds that keep the evening's sun while the key light serves the ground | `setVolumetricClouds` | none |

Limits:

- `setTaaFarMatch`: beyond 10 km only the colour test tells surfaces apart, so what a far island
  uncovers may trail for a few frames. See [temporal-history.md](temporal-history.md).
- `setEnvCloudBlend`: reflections run up to one update behind the clouds.
- `setCloudAerialPerspective`: the clouds in reflections get no haze. Thin clouds before the ground
  want `setVolumetricCloudDepthHistory` as well: a pixel without a distance gets no haze.
- `setAerialFar`: distances are in metres (one unit is a metre), and the haze is worked out for a
  camera near the ground, as without it.
- The haze's strength is `setAerialPerspective`'s.

## A sun of the clouds' own

```ts
// The sun has just set: orange undersides, while the key light is already the moon's.
setVolumetricCloudSun(-0.9, -0.01, -0.4, 1.0, 0.45, 0.18, 4);
clearVolumetricCloudSun();   // the key light again
```

The direction points toward the sun, the colour is linear (0 to 1) and the intensity is in
`setDirectionalLight`'s units. `setVolumetricCloudLight`'s sun multiplier applies to it too.

| Sun's height | Light on the clouds |
|---|---|
| above the horizon, and to 1° under it | full |
| 1° to 4° under | falls smoothly |
| lower | none |

The engine fades the strength only; reddening the colour as the sun sinks is the game's. The key
light still stops lighting the clouds at the horizon.

| What | Takes | Why |
|---|---|---|
| the clouds' sunlight and silver lining, on screen and in reflections | the clouds' sun | it is what the setting is for, and a mirror shows the same clouds |
| how deep the sky's light reaches into a cloud | the clouds' sun, direction only | the march has one depth, toward the sun, and uses it for both |
| the clouds' ambient light itself | the scene's | it comes from the sky and `setAmbientLight` |
| cloud shadows on the ground (`setCloudShadows`) | the key light | they take away the key light, so they must lie along it |
| the haze before the clouds (`setCloudAerialPerspective`) | the sky's sun (`setSunDirection`) | it is the air the sky and the ground are seen through |
| the sky, its sun disc and the sun shafts | the scene's | they do not read the clouds' light |

- The clouds in the environment light the scene a little, as before, so a different sun on them changes
  the reflections and ambient light of models and materials that read the environment, not their
  direct light. Shapes drawn in immediate mode (`drawPlane`, `drawCube`) don't read it.
  `setVolumetricCloudReflections(false)` keeps the clouds out of it.
- A sun that moves slowly is followed as the key light is. After a jump the clouds catch
  up gradually: each pixel is marched every 16 frames (64 at low quality) and moves a quarter of the
  way, so at 60 frames a second nine tenths are there after about 2 seconds (8.5 at low quality).
  Call `resetTemporalHistory` with it to have it at once on screen; reflections follow with
  their next update. The engine does not do so itself: marching
  every pixel costs a frame many times the clouds' usual work, and a sun in motion would ask for it
  each frame.
