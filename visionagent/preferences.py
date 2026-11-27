import base64
import json
import os
from ipaddress import ip_address
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, field_validator

from .config import Endpoint

DEVICES = ("auto","cpu","cuda-low","cuda","remote")


class Connection(BaseModel):
    base_url: str = Field(default="",max_length=500)
    model: str = Field(default="",max_length=150)
    api_key: SecretStr | None = None
    clear_key: bool = False
    thinking: bool | None = None
    input_rate: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    output_rate: float | None = Field(default=None,ge=0,allow_inf_nan=False)

    @field_validator("base_url")
    @classmethod
    def allowed_endpoint(cls,url):
        url = url.strip().rstrip("/")
        if not url:
            return url
        parts = urlsplit(url)
        local = parts.hostname in {"127.0.0.1","localhost","::1"}
        if (not parts.hostname or parts.username or parts.password or parts.fragment or parts.query
                or not (parts.scheme=="https" or (parts.scheme=="http" and local))):
            raise ValueError("Use an HTTPS base URL or local HTTP without embedded credentials.")
        try:
            literal = ip_address(parts.hostname)
        except ValueError:
            literal = None
        if literal and (literal.is_link_local or literal.is_multicast or literal.is_unspecified):
            raise ValueError("Use an explicit provider host or the loopback address for a local service.")
        return url

    def endpoint(self, previous):
        if not self.clear_key and self.api_key is None and previous.api_key.get_secret_value() and (
            urlsplit(previous.base_url).netloc.lower() != urlsplit(self.base_url).netloc.lower()
        ):
            raise ValueError("Provide a new API key or clear the saved key when changing providers.")
        secret = SecretStr("") if self.clear_key else self.api_key or previous.api_key
        return Endpoint(base_url=self.base_url,model=self.model.strip(),api_key=secret,
                        input_rate=self.input_rate,output_rate=self.output_rate,
                        thinking=previous.thinking if self.thinking is None else self.thinking)


class Preferences(BaseModel):
    llm: Connection
    vlm: Connection
    device: Literal["auto","cpu","cuda-low","cuda","remote"] = "auto"
    cloud_images: bool = False
    max_cost_usd: float | None = Field(default=None,gt=0,le=100)
    scheduler_policy: Literal["no-cache", "lru", "resource-aware"] | None = None
    gpu_budget_mib: int | None = Field(default=None, ge=256, le=65536)


def protect(value):
    if not value or os.name!="nt":
        return value
    import win32crypt
    return base64.b64encode(win32crypt.CryptProtectData(value.encode(),"VisionAgent",None,None,None,0)).decode()


def reveal(value):
    if not value or os.name!="nt":
        return value
    import win32crypt
    return win32crypt.CryptUnprotectData(base64.b64decode(value),None,None,None,0)[1].decode()


def settings_path(settings):
    return settings.data_dir / "studio-settings.json"


def apply_persisted(settings):
    path = settings_path(settings)
    if not path.is_file():
        return
    values = json.loads(path.read_bytes())
    for target in ("llm","vlm"):
        values[target]["api_key"] = reveal(values[target]["api_key"])
        setattr(settings,target,Endpoint.model_validate(values[target]))
    if settings.device!="remote":
        settings.device = values["device"]
    settings.cloud_images = values["cloud_images"]
    settings.max_cost_usd = values["max_cost_usd"]
    for option in ("scheduler_policy", "gpu_budget_mib"):
        if values.get(option) is not None:
            setattr(settings, option, values[option])


def public(settings):
    def connection(endpoint):
        return {**endpoint.model_dump(exclude={"api_key"}),"has_key":bool(endpoint.api_key.get_secret_value())}
    return {"llm":connection(settings.llm),"vlm":connection(settings.vlm),"device":settings.device,
            "cloud_images":settings.cloud_images,"max_cost_usd":settings.max_cost_usd,
            "weight_path":str(settings.weights.parent),"provider_mode":settings.provider_mode,
            "scheduler_policy":settings.scheduler_policy,"gpu_budget_mib":settings.gpu_budget_mib,
            "storage":"Windows DPAPI (current user)" if os.name=="nt" else "Local file with mode 0600"}


def persist(settings, values):
    if values.device == "remote" and settings.device != "remote":
        raise ValueError("Configure remote detection through DEVICE and REMOTE_MODEL_URL in the environment.")
    llm, vlm = values.llm.endpoint(settings.llm),values.vlm.endpoint(settings.vlm)
    def secure(endpoint):
        return {**endpoint.model_dump(exclude={"api_key"}),"api_key":protect(endpoint.api_key.get_secret_value())}
    record = {**values.model_dump(exclude={"llm","vlm"}),"llm":secure(llm),"vlm":secure(vlm)}
    path = settings_path(settings)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        temp = Path(stream.name)
        stream.write(json.dumps(record,ensure_ascii=False).encode())
    try:
        if os.name!="nt":
            temp.chmod(0o600)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    apply_persisted(settings)
