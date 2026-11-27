from .plans import Budget, Node, Plan, Predicate, output

DEMOS = {
    "objects": "开放词汇检测与实例分割",
    "traffic": "交通流量与视频追踪",
    "room": "室内空间与三维点云",
    "sfm": "多视角稀疏重建",
    "inspection": "工业异常质检",
    "dataset": "批量标注与数据集导出",
    "nearest": "最近三个物体的独立点云",
}


def compile_workflow(dispatch, goal, inputs, profile):
    def task(node_id, tool, **parameters):
        return Node(id=node_id, tool=tool, parameters=parameters)

    if "plan" in dispatch:
        return Plan.model_validate(dispatch["plan"])
    if "tool" in dispatch:
        nodes = [task("result", dispatch["tool"], **dispatch["parameters"])]
    else:
        first, *rest = inputs
        demo = dispatch["demo"]
        if demo in {"objects", "room", "nearest"}:
            queries = ["cat", "person"] if demo == "objects" else ["chair", "sofa", "table", "lamp"]
            nodes = [
                task("detect", "detect_open_vocab", artifact_id=first, queries=queries),
                Node(id="segment", tool="segment_instances",
                     parameters={"artifact_id": first, "detections_id": output("detect", "detections_data")},
                     condition=Predicate(node="detect", field="total")),
            ]
            if demo != "objects":
                nodes.extend([
                    task("depth", "estimate_depth", artifact_id=first),
                    task("geometry", "make_point_cloud", artifact_id=first, depth_id=output("depth", "depth_data"),
                         instances_id=output("segment", "instances_data", optional=True),
                         nearest=3 if demo == "nearest" else None),
                ])
        elif demo == "traffic":
            nodes = [
                task("tracks", "track_video", artifact_id=first, labels=["car", "truck", "bus"], threshold=0.20,
                     line=[0, 0.72, 1, 0.72], region=[0.1, 0.25, 0.9, 0.95]),
                task("counts", "video_count_windows", artifact_id=output("tracks", "tracks_data")),
            ]
        elif demo == "sfm":
            nodes = [task("reconstruct", "reconstruct_scene", artifact_id=first, image_ids=rest)]
        elif demo == "inspection":
            nodes = [
                task("normal", "train_inspection", artifact_id=first, reference_ids=rest[:2], project="Reference parts"),
                task("inspect", "inspect_samples", artifact_id=rest[2], sample_ids=rest[3:],
                     model_id=output("normal", "inspection_model")),
            ]
        elif demo == "dataset":
            nodes = [
                task("dataset", "create_dataset", artifact_id=first, image_ids=rest, classes=["person", "cat"]),
                task("label", "auto_label_dataset", artifact_id=output("dataset", "dataset_data"), segmentation=True),
                task("coco", "export_dataset", artifact_id=output("label", "dataset_data"), format="coco-segmentation"),
                task("yolo", "export_dataset", artifact_id=output("label", "dataset_data"), format="yolo-segmentation"),
            ]
        else:
            raise ValueError("Unknown workflow.")
    return Plan(goal=goal[:1000], nodes=nodes, profile=profile, budget=Budget(seconds=900))
