"""Typed workflow descriptions and session-scoped artifact bindings."""
import re
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import hardware

IDENTIFIER = re.compile(r"^[0-9a-f]{32}$")
ID = r"^[a-z][a-z0-9_-]{0,31}$"
SENTINEL = "0" * 32
PROFILE = Literal["fast", "balanced", "precise"]


class GraphError(ValueError):
    pass


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ArtifactRef(Strict):
    node: str = Field(pattern=ID)
    kind: str = Field(min_length=1, max_length=40)
    index: int = Field(default=0, ge=0, le=100)
    optional: bool = False


class Predicate(Strict):
    node: str = Field(pattern=ID)
    field: str = Field(pattern=r"^[a-z_][a-z0-9_]{0,39}$")
    operator: Literal["gt", "ge", "eq", "ne"] = "gt"
    value: int | float | str | bool = 0

    def matches(self, results):
        result = results.get(self.node)
        if result is None or self.field not in result["data"]:
            return False
        actual = result["data"][self.field]
        if self.operator == "eq":
            return actual == self.value
        if self.operator == "ne":
            return actual != self.value
        if not isinstance(actual, (int, float)) or not isinstance(self.value, (int, float)):
            return False
        return actual > self.value if self.operator == "gt" else actual >= self.value


class Node(Strict):
    id: str = Field(pattern=ID)
    tool: str = Field(min_length=1, max_length=64)
    parameters: dict = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list, max_length=24)
    condition: Predicate | None = None
    timeout: int | None = Field(default=None, ge=1, le=540)
    retries: int = Field(default=0, ge=0, le=2)
    verify: Literal["schema", "vision"] = "vision"


class Budget(Strict):
    seconds: int = Field(default=600, ge=5, le=900)
    max_api_calls: int = Field(default=6, ge=2, le=10)
    max_tokens: int = Field(default=24000, ge=512, le=48000)
    max_replans: int = Field(default=2, ge=0, le=3)


class SemanticReview(Strict):
    verdict: Literal["supported", "uncertain", "incomplete"]
    reason: str = Field(min_length=1, max_length=800)


class Plan(Strict):
    goal: str = Field(min_length=1, max_length=1000)
    nodes: list[Node] = Field(min_length=1, max_length=24)
    budget: Budget = Field(default_factory=Budget)
    profile: PROFILE = "balanced"
    semantic_verify: bool = False


# Tools can accept multiple kinds as a whole. Per-field overrides distinguish the main
# image from secondary inputs such as an aligned depth field or a normal reference bank.
ARTIFACT_FIELDS = {
    "detections_id": ("detections_data",), "depth_id": ("depth_data",),
    "instances_id": ("instances_data",), "mask_id": ("mask",),
    "model_id": ("inspection_model",), "reference_id": ("image", "annotation"),
    "image_ids": ("image", "annotation"), "reference_ids": ("image", "annotation"),
    "sample_ids": ("image", "annotation"),
}


def output(node, kind, index=0, optional=False):
    return {"$artifact": ArtifactRef(node=node, kind=kind, index=index, optional=optional).model_dump()}


def map_artifacts(value, handle):
    if isinstance(value, list):
        return [map_artifacts(item, handle) for item in value]
    if isinstance(value, dict) and set(value) == {"$artifact"}:
        return handle(ArtifactRef.model_validate(value["$artifact"]))
    if isinstance(value, str) and IDENTIFIER.fullmatch(value):
        return handle(value)
    if value is None:
        return None
    raise GraphError("Artifact fields must contain an attached ID or a typed node output.")


def kinds_for(tool, field):
    if field == "artifact_id":
        return tool.modalities[:1] if len(tool.modalities) > 1 and tool.id in {
            "make_point_cloud", "inspect_samples"
        } else tool.modalities
    return ARTIFACT_FIELDS.get(field)


class Graph:
    def __init__(self, plan, tools, attachments, *, available=None):
        self.plan = plan
        self.nodes = {node.id: node for node in plan.nodes}
        self.tools = tools
        self.parents = {}
        self.attachments = dict(attachments)
        if len(self.nodes) != len(plan.nodes):
            raise GraphError("Node IDs must be unique.")
        for node in plan.nodes:
            tool = tools.get(node.tool)
            if tool is None or (available is not None and node.tool not in available):
                raise GraphError(f"Unavailable tool: {node.tool}.")
            self.parents[node.id] = self._validate_node(node, tool)
        try:
            self.order = tuple(TopologicalSorter({node: sorted(deps) for node, deps in self.parents.items()}).static_order())
        except CycleError as error:
            raise GraphError("Workflow contains a dependency cycle.") from error

    def _validate_node(self, node, tool):
        dependencies = set(node.depends_on)
        if node.condition:
            dependencies.add(node.condition.node)
        parsed = {}
        for field, value in node.parameters.items():
            kinds = kinds_for(tool, field)
            if kinds is None:
                if isinstance(value, dict) and "$artifact" in value:
                    raise GraphError(f"{field} does not accept an artifact reference.")
                parsed[field] = value
                continue

            def validate(reference):
                if isinstance(reference, str):
                    asset = self.attachments.get(reference)
                    if asset is None or asset["kind"] not in kinds:
                        raise GraphError(f"{node.id}.{field} has an unattached or incompatible artifact.")
                else:
                    upstream = self.nodes.get(reference.node)
                    source_tool = self.tools.get(upstream.tool) if upstream else None
                    if source_tool is None or reference.kind not in kinds or reference.kind not in source_tool.artifacts:
                        raise GraphError(f"{node.id}.{field} references an incompatible upstream output.")
                    if reference.optional and tool.args.model_fields[field].is_required():
                        raise GraphError(f"{node.id}.{field} requires a non-optional artifact.")
                    dependencies.add(reference.node)
                return SENTINEL

            if field not in tool.args.model_fields:
                raise GraphError(f"{node.id} has an unknown input {field}.")
            parsed[field] = map_artifacts(value, validate)
        if not dependencies.issubset(self.nodes):
            raise GraphError(f"{node.id} depends on an unknown node.")
        tool.args.model_validate(parsed)
        return dependencies

    def downstream(self, changed):
        affected = set(changed)
        for ident in self.order:
            if self.parents[ident] & affected:
                affected.add(ident)
        return affected

    def resolve(self, node, results):
        values = {}

        def resolve(reference):
            if isinstance(reference, str):
                return reference
            upstream = results.get(reference.node, {})
            matches = [item["id"] for item in upstream.get("artifacts", []) if item["kind"] == reference.kind]
            if reference.index < len(matches):
                return matches[reference.index]
            if reference.optional:
                return None
            raise GraphError(f"{reference.node} did not produce {reference.kind}[{reference.index}].")

        tool = self.tools[node.tool]
        for field, value in node.parameters.items():
            values[field] = map_artifacts(value, resolve) if kinds_for(tool, field) else value
        return tool.args.model_validate(values)

    def lane(self, ident, settings):
        tool = self.tools[self.nodes[ident].tool]
        remote_detector = tool.id == "detect_objects" or (
            tool.id == "track_video" and self.nodes[ident].parameters.get("detector", "ssdlite") == "ssdlite"
        )
        if tool.resources == "remote" or (settings.device == "remote" and remote_detector):
            return "api"
        if "CUDA" in tool.resources and settings.device not in {"cpu", "remote"} and hardware()["cuda"]:
            return "gpu"
        return "cpu"

    def public(self):
        plan = self.plan.model_dump(mode="json")
        for node in plan["nodes"]:
            ident = node["id"]
            tool = self.tools[self.nodes[ident].tool]
            node.update(dependencies=sorted(self.parents[ident]), resources=tool.resources,
                        model=tool.model, outputs=list(tool.artifacts), timeout=node["timeout"] or tool.timeout)
        return plan


def report(summary, states, locale="zh"):
    def text(zh, en):
        return en if locale == "en" else zh

    translations = {
        "counts": text("类别统计", "Counts"), "tracks": text("轨迹", "Tracks"), "crossings": text("跨线次数", "Crossings"), "point_count": text("点数", "Points"),
        "registered_images": text("注册视图", "Registered views"), "anomalies": text("异常样本", "Anomalies"), "annotations": text("标注数", "Annotations"),
        "format": text("导出格式", "Export format"), "scale": text("尺度", "Scale"), "units": text("单位", "Units"),
    }
    lines = []
    for node, result in summary.items():
        rows = []
        for key, label in translations.items():
            if key not in result["data"]:
                continue
            value = result["data"][key]
            if isinstance(value, dict):
                value = text("、", ", ").join(f"{name} × {count}" for name, count in value.items())
            rows.append(f"{label} {value}")
        if result["data"].get("objects"):
            objects = sorted(result["data"]["objects"], key=lambda item: -item["depth"]["median"])
            rows.append(text("由近至远 ", "Nearest to farthest ") + " → ".join(item["label"] for item in objects))
        if rows:
            lines.append(f"- **{node}** · " + " · ".join(rows))
    for node, state in states.items():
        if state["state"] in {"skipped", "cancelled"}:
            status = text("已跳过", "Skipped") if state["state"] == "skipped" else text("已取消", "Cancelled")
            lines.append(f"- **{node}** · {status}")
    title = text("已执行的视觉分析", "Completed visual analysis")
    empty = text("请在工作区查看本次任务的产物和节点详情。", "See the workspace for artifacts and node details.")
    return title + "\n\n" + ("\n".join(lines) if lines else empty)
