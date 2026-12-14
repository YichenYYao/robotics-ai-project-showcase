"""Generate synchronized RGB, depth, masks and 2D boxes with Isaac Replicator."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import traceback

from isaacsim import SimulationApp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=117)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    app = SimulationApp({"headless": True, "active_cuda_gpus": [args.gpu], "physics_gpu": args.gpu,
                         "multi_gpu": False, "renderer": "PathTracing", "samples_per_pixel_per_frame": 12, "width": 1280, "height": 720})
    try:
        import carb.settings
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        rng = random.Random(args.seed)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        rep.orchestrator.set_capture_on_play(False)
        carb.settings.get_settings().set("/rtx/post/dlss/enabled", False)

        def color(prim, rgb):
            UsdGeom.Gprim(prim).CreateDisplayColorAttr().Set([Gf.Vec3f(*rgb)])

        rep.functional.create.xform(name="World")
        bbox = UsdGeom.Cube.Define(stage, "/World/Backdrop")
        bbox.CreateSizeAttr(1)
        bbox.AddTranslateOp().Set(Gf.Vec3d(0,0,-.09))
        bbox.AddScaleOp().Set(Gf.Vec3f(8,8,.18))
        light = UsdLux.DomeLight.Define(stage, "/World/Dome")
        key = UsdLux.SphereLight.Define(stage, "/World/Key")
        key.CreateRadiusAttr(.50)
        key.AddTranslateOp().Set(Gf.Vec3d(-2.2,-3.0,4.2))
        key.CreateIntensityAttr(1050)
        objects = []
        for kind, geometry, base_xy, shade in (
            ("cube", UsdGeom.Cube, (-.74,-.50), (.86,.22,.09)),
            ("sphere", UsdGeom.Sphere, (.68,-.48), (.06,.52,.75)),
            ("cylinder", UsdGeom.Cylinder, (.0,.64), (.82,.60,.08)),
        ):
            shape = geometry.Define(stage, "/World/" + kind)
            prim = shape.GetPrim()
            if kind == "cube":
                shape.CreateSizeAttr(.55)
            else:
                shape.CreateRadiusAttr(.275)
            if kind == "cylinder":
                shape.CreateHeightAttr(.55)
            transform = UsdGeom.Xformable(prim)
            offset = transform.AddTranslateOp()
            yaw = transform.AddRotateZOp()
            color(prim, shade)
            rep.functional.modify.semantics(prim, {"class": kind}, mode="add")
            objects.append((kind, base_xy, offset, yaw))

        camera = rep.functional.create.camera(position=(2.8,-3.9,3.25), look_at=(0,0,.15),
                                              parent="/World", name="Camera")
        product = rep.create.render_product(camera, (1280,720), name="Dataset")
        backend = rep.backends.get("DiskBackend")
        backend.initialize(output_dir=str(output))
        writer = rep.writers.get("BasicWriter")
        writer.initialize(backend=backend,rgb=True,distance_to_camera=True,bounding_box_2d_tight=True,
                          semantic_segmentation=True,colorize_semantic_segmentation=True)
        writer.attach(product)
        variations = []
        for index in range(args.count):
            colors = [rng.uniform(.18,.32),rng.uniform(.23,.41),rng.uniform(.28,.50)]
            light_color = [rng.uniform(.72,1.0) for _ in range(3)]
            intensity = rng.uniform(425,780)
            color(bbox.GetPrim(),colors)
            light.CreateIntensityAttr().Set(intensity)
            light.CreateColorAttr().Set(Gf.Vec3f(*light_color))
            poses = {}
            for kind, (x,y), offset, yaw in objects:
                pos = (x+rng.uniform(-.20,.20),y+rng.uniform(-.20,.20),.275)
                angle = rng.uniform(-75,75)
                offset.Set(Gf.Vec3d(*pos))
                yaw.Set(angle)
                poses[kind] = {"position_m":pos,"yaw_deg":angle}
            rep.orchestrator.step(delta_time=0.0,rt_subframes=12)
            variations.append(dict(frame=index,background_rgb=colors,dome_color=light_color,
                                   dome_intensity=intensity,poses=poses))
            print(f"Captured frame {index}",flush=True)
        rep.orchestrator.wait_until_complete()
        writer.detach()
        product.destroy()
        (output/"manifest.json").write_text(json.dumps(dict(seed=args.seed,captures=variations,
            isaacsim=version("isaacsim"),resolution=[1280,720]),indent=2))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
