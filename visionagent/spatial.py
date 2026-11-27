from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .contracts import Arguments, ToolResult
from .models import ModelError
from .onnx_backend import DEPTH_SIZE
from .profiling import measure
from .scheduler import PROFILE, mixed_precision
from .tools import Tool
from .vision2d import read_json, save_image, save_json, source

DEPTH_KIND = "relative_inverse_depth"
MAPS = {"magma": cv2.COLORMAP_MAGMA, "turbo": cv2.COLORMAP_TURBO, "viridis": cv2.COLORMAP_VIRIDIS}


class DepthArgs(Arguments):
    color: Literal["magma", "turbo", "viridis"] = "magma"


class GeometryArgs(Arguments):
    depth_id: str
    instances_id: str | None = None
    nearest: int | None = Field(default=None, ge=1, le=24)
    focal_pixels: float | None = Field(default=None, gt=0, le=50000)
    stride: int = Field(default=3, ge=2, le=32)
    voxel: float = Field(default=0.003, ge=0, le=2)
    filter_outliers: bool = False
    crop_xyz: tuple[float, float, float, float, float, float] | None = None


class SampleDepthArgs(Arguments):
    point: tuple[int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    mask_id: str | None = None


class ReconstructionArgs(Arguments):
    image_ids: list[str] = Field(min_length=1, max_length=11, description="Other views of the same scene.")
    max_image_size: int = Field(default=1400, ge=480, le=2400)


class CloudStatsArgs(Arguments):
    points: tuple[tuple[float,float,float],tuple[float,float,float]] | None = None
    meters_per_unit: float | None = Field(default=None,gt=0,le=10000,
        description="Optional scale from independently calibrated geometry or a known physical reference.")


def depth(ctx, args, bank):
    image = source(ctx, args.artifact_id)

    def forward(model, processor, device):
        size = DEPTH_SIZE[PROFILE.get()]
        with measure("preprocess_ms"):
            batch = processor(images=image, size={"height": size, "width": size}, return_tensors="pt")
        with measure("input_transfer_ms"):
            batch = batch.to(device)
        with measure("forward_dispatch_ms"):
            prediction = model(**batch)
        with measure("postprocess_ms"):
            results = processor.post_process_depth_estimation(prediction, target_sizes=[(image.height,image.width)])
        with measure("output_transfer_ms"):
            return results[0]["predicted_depth"].float().cpu().numpy()

    shape = None
    if bank.settings.onnx_cpu:
        from transformers.models.dpt.image_processing_dpt import get_resize_output_image_size

        shape = get_resize_output_image_size(np.asarray(image), DEPTH_SIZE[PROFILE.get()], True, 14, "channels_last")
    values, metrics = bank.run("depth-anything", forward, onnx_shape=shape)
    if not np.isfinite(values).all():
        raise ValueError("Depth inference produced non-finite values.")
    lower, upper = np.percentile(values, [2, 98]).tolist()
    normal = np.clip((values - lower) / max(upper-lower, 1e-6), 0, 1)
    cmap = cv2.cvtColor(cv2.applyColorMap((normal*255).astype(np.uint8), MAPS[args.color]), cv2.COLOR_BGR2RGB)
    raw = BytesIO()
    np.savez_compressed(raw, depth=values.astype("<f4"), source=np.asarray(args.artifact_id),
                        kind=np.asarray(DEPTH_KIND))
    field = ctx.save("depth-float32.npz", "application/octet-stream", "depth_data", raw.getvalue())
    # Lightweight browser access to pixel values is through the bounded sample API.
    data = {**metrics, "width": image.width, "height": image.height, "source_artifact_id": args.artifact_id,
            "depth_id": field["id"], "scale": DEPTH_KIND, "units": "arbitrary",
            "meaning": "Higher model values indicate nearer surfaces; values are not meters.",
            "normalization": {"p02": lower, "p98": upper}, "color_map": args.color}
    thumb = Image.fromarray((normal*255).astype(np.uint8))
    return ToolResult(kind="depth", data=data, artifacts=[
        save_image(ctx, Image.fromarray(cmap), "depth.png", "depth"),
        save_image(ctx, thumb, "depth-normalized.png", "depth_luma"), field, save_json(ctx, "depth.json", data),
    ])


def load_depth(path):
    with np.load(path, allow_pickle=False) as arrays:
        values, source_id, kind = arrays["depth"], str(arrays["source"]), str(arrays["kind"])
    if values.ndim != 2 or kind != DEPTH_KIND:
        raise ValueError("Unsupported depth field.")
    return values, source_id


def depth_stats(values, point=None, box=None, mask=None):
    h, w = values.shape
    if point:
        x,y = point
        if not 0 <= x < w or not 0 <= y < h:
            raise ValueError("Depth point is outside the image.")
        return {"x": x, "y": y, "value": float(values[y,x]), "scale": DEPTH_KIND}
    if box:
        x1,y1,x2,y2 = box
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            raise ValueError("Depth region is outside the image.")
        values = values[y1:y2,x1:x2]
    elif mask is not None:
        if mask.shape != values.shape or not mask.any():
            raise ValueError("The mask has no valid pixels in this depth field.")
        values = values[mask]
    return {"count": int(values.size), "minimum": float(values.min()), "maximum": float(values.max()),
            "median": float(np.median(values)), "mean": float(values.mean()), "scale": DEPTH_KIND}


def sample_depth(ctx, args):
    values, source_id = load_depth(ctx.get(args.artifact_id, "depth_data")[1])
    if sum(option is not None for option in (args.point,args.box,args.mask_id)) > 1:
        raise ValueError("Provide one point, box, or mask.")
    mask = None
    if args.mask_id:
        mask = np.asarray(Image.open(ctx.get(args.mask_id,"mask")[1]).convert("L")) > 0
    return ToolResult(kind="metadata", data={**depth_stats(values,args.point,args.box,mask),
                                            "source_artifact_id": source_id})


def backproject(values, focal, stride):
    ys, xs = np.mgrid[0:values.shape[0]:stride,0:values.shape[1]:stride]
    q = values[ys,xs]
    lower, upper = np.percentile(values,[2,98])
    inverse = 0.25 + 0.75 * np.clip((q-lower)/max(upper-lower,1e-6),0,1)
    z = 1/inverse
    points = np.stack([(xs-(values.shape[1]-1)/2)*z/focal, -(ys-(values.shape[0]-1)/2)*z/focal, z], axis=-1)
    return points.reshape(-1,3), ys.ravel(), xs.ravel()


def make_cloud(points, colors):
    try:
        import open3d as o3d
    except ImportError as error:
        raise ModelError("Install the spatial profile to use Open3D.") from error
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(float))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(float))
    return o3d, cloud


def ply(ctx, o3d, cloud, file):
    with TemporaryDirectory(dir=ctx.store.root) as folder:
        path = Path(folder) / file
        if not o3d.io.write_point_cloud(str(path),cloud):
            raise ValueError("Unable to write the PLY file.")
        return ctx.save(file,"application/octet-stream","point_cloud",path.read_bytes())


def cloud(ctx, args):
    image = source(ctx,args.artifact_id)
    values, source_id = load_depth(ctx.get(args.depth_id,"depth_data")[1])
    if source_id != args.artifact_id or values.shape != (image.height,image.width):
        raise ValueError("Depth field must come from the selected image.")
    focal = args.focal_pixels or max(image.size) * 0.9
    stride = max(args.stride, int(np.ceil(np.sqrt(values.size / 150000))))
    points, ys, xs = backproject(values, focal, stride)
    colors = np.asarray(image)[ys,xs]/255
    o3d, geometry = make_cloud(points, colors)
    if args.voxel:
        geometry = geometry.voxel_down_sample(args.voxel)
    if args.filter_outliers and len(geometry.points) > 24:
        geometry, _ = geometry.remove_statistical_outlier(nb_neighbors=20,std_ratio=2.0)
    if args.crop_xyz:
        lower = np.asarray(args.crop_xyz[:3])
        upper = np.asarray(args.crop_xyz[3:])
        if not (lower < upper).all():
            raise ValueError("Crop requires ascending XYZ bounds.")
        geometry = geometry.crop(o3d.geometry.AxisAlignedBoundingBox(lower,upper))
    if not len(geometry.points):
        raise ValueError("No point survives the filters.")
    assets = [ply(ctx,o3d,geometry,"scene.ply")]
    objects = []
    if args.instances_id:
        instances = read_json(ctx,args.instances_id,"instances_data")
        if instances["source_artifact_id"] != args.artifact_id:
            raise ValueError("Instances belong to another source image.")
        candidates = []
        for row in instances["instances"]:
            mask = np.asarray(Image.open(ctx.get(row["mask_artifact_id"],"mask")[1]).convert("L")) > 0
            selection = mask[ys,xs]
            if selection.any():
                candidates.append((row, selection, depth_stats(values, mask=mask)))
        if args.nearest is not None:
            candidates = sorted(candidates, key=lambda item: -item[2]["median"])[:args.nearest]
        for row, selection, stats in candidates:
            _, subcloud = make_cloud(points[selection], colors[selection])
            bounds = subcloud.get_axis_aligned_bounding_box()
            filename = f"object-{int(row['instance_id'])}.ply"
            artifact = ply(ctx,o3d,subcloud,filename)
            assets.append(artifact)
            objects.append({"instance_id": row["instance_id"], "label": row["label"],
                            "center": bounds.get_center().tolist(), "min": bounds.min_bound.tolist(),
                            "max": bounds.max_bound.tolist(), "depth": stats,
                            "point_cloud_id": artifact["id"]})
    near_order = sorted(objects,key=lambda obj: -obj["depth"]["median"])
    relations = [{"nearer": left["instance_id"],"farther":right["instance_id"]}
                 for left,right in zip(near_order,near_order[1:])]
    layout = [{"a": left["instance_id"], "b": right["instance_id"],
               "horizontal": "left" if left["center"][0] < right["center"][0] else "right",
               "vertical": "above" if left["center"][1] > right["center"][1] else "below",
               "center_distance": float(np.linalg.norm(np.asarray(left["center"])-np.asarray(right["center"])))}
              for index,left in enumerate(objects) for right in objects[index+1:]]
    data = {"source_artifact_id":args.artifact_id, "depth_id":args.depth_id, "point_count":len(geometry.points),
            "geometry":"relative_depth_backprojection", "units":"arbitrary", "camera":{"focal_pixels":focal,
            "principal_point":[(image.width-1)/2,(image.height-1)/2],"estimated":args.focal_pixels is None},
            "axes":"x right, y up, z away from camera", "objects":objects, "relations":relations, "layout":layout}
    return ToolResult(kind="point_cloud",data=data,artifacts=[*assets,save_json(ctx,"geometry.json",data)])


def reconstruct(ctx, args):
    try:
        import pycolmap
    except ImportError as error:
        raise ModelError("Install the spatial profile to use PyCOLMAP.") from error
    identifiers = list(dict.fromkeys([args.artifact_id,*args.image_ids]))
    if len(identifiers) < 2:
        raise ValueError("Upload two or more distinct overlapping views.")
    with TemporaryDirectory(dir=ctx.store.root) as folder:
        root = Path(folder)
        images, output = root/"images",root/"maps"
        images.mkdir()
        output.mkdir()
        for index, ident in enumerate(identifiers):
            image = source(ctx,ident)
            image.thumbnail((args.max_image_size,args.max_image_size))
            image.save(images/f"view-{index+1:02d}.jpg",quality=92)
        database = root/"sfm.db"
        ctx.emit("progress",{"name":"reconstruct_scene","stage":"SIFT features","done":0,"total":3})
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.num_threads = 4
        pycolmap.extract_features(database,images,device=pycolmap.Device.cpu,extraction_options=extraction)
        ctx.check()
        ctx.emit("progress",{"name":"reconstruct_scene","stage":"Exhaustive matching","done":1,"total":3})
        matching = pycolmap.FeatureMatchingOptions()
        matching.num_threads = 4
        pycolmap.match_exhaustive(database,device=pycolmap.Device.cpu,matching_options=matching)
        ctx.check()
        ctx.emit("progress",{"name":"reconstruct_scene","stage":"Incremental mapping","done":2,"total":3})
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = 4
        options.min_model_size = 2
        options.mapper.init_min_tri_angle = 1.5
        maps = pycolmap.incremental_mapping(database,images,output,options)
        if not maps:
            raise ValueError("SfM could not register a scene. Use overlapping views with texture and parallax.")
        best = max(maps.values(), key=lambda model:model.num_reg_images())
        if best.num_points3D() == 0:
            raise ValueError("SfM registered cameras without triangulating points.")
        points = np.array([point.xyz for point in best.points3D.values()])
        colors = np.array([point.color for point in best.points3D.values()])/255
        o3d, geometry = make_cloud(points,colors)
        asset = ply(ctx,o3d,geometry,"reconstruction.ply")
        cameras = [{"name":view.name,"center":view.projection_center().tolist(),
                    "world_to_camera":view.cam_from_world().matrix().tolist()}
                   for view in best.images.values() if view.has_pose]
        data = {"model":"PyCOLMAP","version":pycolmap.__version__,"device":"cpu","geometry":"sparse_sfm",
                "units":"arbitrary","scale":"uncalibrated_similarity","registered_images":best.num_reg_images(),
                "supplied_images":len(identifiers),"point_count":best.num_points3D(),
                "reprojection_error_pixels":best.compute_mean_reprojection_error(),"cameras":cameras}
        return ToolResult(kind="point_cloud",data=data,artifacts=[asset,save_json(ctx,"reconstruction.json",data)])


def estimate_camera(ctx, args, bank):
    from torchvision.transforms.functional import to_tensor

    image = source(ctx, args.artifact_id)
    image.thumbnail((1080, 1080))

    def forward(model, _, device):
        tokens = {"fast": 768, "balanced": 1200, "precise": 1600}[PROFILE.get()]
        output = model.infer(to_tensor(image).to(device), num_tokens=tokens,
                             use_fp16=mixed_precision(bank.settings, device))
        return {key: value.cpu().numpy() for key, value in output.items()}, hasattr(model, "scale_head")

    (field, metric), metrics = bank.run("moge2", forward)
    points = field["points"]
    valid = field["mask"] & np.isfinite(points).all(axis=-1)
    valid &= points[:, :, 2] > 0
    if not valid.any():
        raise ValueError("MoGe did not produce any valid geometry.")
    stride = max(2, int(np.ceil(np.sqrt(valid.size / 150000))))
    selected = np.zeros_like(valid)
    selected[::stride, ::stride] = valid[::stride, ::stride]
    geometry = points[selected].copy()
    geometry[:, 1] *= -1
    o3d, cloud = make_cloud(geometry, np.asarray(image)[selected] / 255)
    raw = BytesIO()
    np.savez_compressed(raw, points=points, depth=field["depth"], mask=valid,
                        intrinsics=field["intrinsics"], normal=field.get("normal", np.empty(0)))
    data = {**metrics, "source_artifact_id":args.artifact_id,"width":image.width,"height":image.height,
            "geometry":"moge2_single_view","scale":"learned_metric_estimate" if metric else "uncalibrated",
            "units":"estimated_meters" if metric else "arbitrary","point_count":len(cloud.points),
            "valid_pixels":int(valid.sum()),"intrinsics_normalized":field["intrinsics"].tolist(),
            "axes":"PLY x right, y up, z away from camera"}
    return ToolResult(kind="point_cloud",data=data,artifacts=[
        ply(ctx,o3d,cloud,"moge-scene.ply"),
        ctx.save("moge-point-map.npz","application/octet-stream","geometry_data",raw.getvalue()),
        save_image(ctx,Image.fromarray(valid.astype(np.uint8)*255),"geometry-mask.png","mask"),
        save_json(ctx,"moge-camera.json",data)])


def inspect_cloud(ctx, args):
    try:
        import open3d as o3d
    except ImportError as error:
        raise ModelError("Install the spatial profile to inspect PLY geometry.") from error
    path = ctx.get(args.artifact_id,"point_cloud")[1]
    geometry = o3d.io.read_point_cloud(str(path),format="ply")
    points = np.asarray(geometry.points)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("The PLY contains no valid point geometry.")
    scale = args.meters_per_unit or 1.0
    data = {"point_count":len(points),"min":(points.min(axis=0)*scale).tolist(),
            "max":(points.max(axis=0)*scale).tolist(),"centroid":(points.mean(axis=0)*scale).tolist(),
            "units":"meters_using_supplied_scale" if args.meters_per_unit else "point_cloud_units",
            "meters_per_unit":args.meters_per_unit,"source_artifact_id":args.artifact_id}
    if args.points:
        first,second = np.asarray(args.points)
        if not np.isfinite([first,second]).all():
            raise ValueError("Measurement coordinates must be finite.")
        data["distance"] = float(np.linalg.norm(first-second)*scale)
    return ToolResult(kind="metadata",data=data,artifacts=[save_json(ctx,"point-cloud-stats.json",data)])


def tools(bank):
    return [
        Tool("estimate_depth","Estimate relative depth","Depth Anything V2 Small produces aligned relative inverse depth.",
             DepthArgs,("image",),lambda c,a:depth(c,a,bank),("depth","depth_data"),"depth-anything","CPU / CUDA",150),
        Tool("sample_depth","Inspect depth","Get pixel or region statistics from a relative depth artifact.",
             SampleDepthArgs,("depth_data",),sample_depth),
        Tool("make_point_cloud","Build an approximate point cloud","Backproject relative depth. Optional instances produce object clouds and relations.",
             GeometryArgs,("image","depth_data"),cloud,("point_cloud","structured"),"Open3D","CPU",180),
        Tool("reconstruct_scene","Reconstruct multiple views","CPU SIFT, matching and incremental SfM for overlapping images.",
             ReconstructionArgs,("image",),reconstruct,("point_cloud","structured"),"PyCOLMAP","CPU",540),
        Tool("estimate_camera_geometry","Estimate camera geometry","MoGe-2 estimates point maps, camera intrinsics and valid pixels.",
             Arguments,("image",),lambda c,a:estimate_camera(c,a,bank),("point_cloud","geometry_data","mask"),
             "moge2","CPU / CUDA",240),
        Tool("inspect_point_cloud","Inspect point cloud","Read PLY bounds and optional XYZ distance with a supplied verified scale.",
             CloudStatsArgs,("point_cloud",),inspect_cloud,("structured",),"Open3D","CPU",90),
    ]
