import { Model } from '../core/types';

declare function bloom_set_model_impulse_bend(handle: number, amount: number, height: number): number;

/** Bend a loaded model (glTF or scan, drawn with the engine's own model material) in the impulse field: it leans
 *  `amount` metres at full push from the bush spring (setFoliageInteractor, setImpulseSpring) and the splats' slope,
 *  sinks by `amount` where grass is flattened (splats and trample memory), and gives way to the live interactors.
 *  A vertex's share is (its height above the model's origin / `height`)², at most 1, so the root stays put: nothing
 *  has to be authored into the mesh. Static draws only; the scene pass and the sun's shadow cascades bend it alike.
 *  0 turns it off. False for a negative amount, a height not above 0 or a value that is not finite. */
export function setModelImpulseBend(model: Model, amount: number, height: number): boolean {
  return bloom_set_model_impulse_bend(model.handle, amount, height) !== 0;
}
