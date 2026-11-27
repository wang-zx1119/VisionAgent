from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from visionagent.config import Settings
from visionagent.datasets import Dataset, Sample, splits_for
from visionagent.spatial import backproject, depth_stats
from visionagent.video import crossing
from visionagent.vision2d import uncompressed_rle


def test_inverse_depth_backprojection_order():
    values = np.array([[1.0,2.0,3.0],[1.0,2.0,3.0]])
    points,y,x = backproject(values,100,1)
    assert points[0,2]>points[2,2]
    assert depth_stats(values,point=(2,1))=={"x":2,"y":1,"value":3.0,"scale":"relative_inverse_depth"}
    assert len(points)==len(y)==len(x)==6


def test_rle_counts_fortran_order():
    mask = np.array([[1,0,1],[1,1,0]],dtype=np.uint8)
    encoded = uncompressed_rle(mask)
    restored = np.repeat(np.arange(len(encoded["counts"]))%2,encoded["counts"]).reshape(mask.shape,order="F")
    assert np.array_equal(mask,restored)
    assert encoded["counts"][0]==0


def test_finite_line_intersection_and_directions():
    assert crossing((0,0),(10,0),(4,-3),(4,3))=="negative_to_positive"
    assert crossing((0,0),(10,0),(4,3),(4,-3))=="positive_to_negative"
    assert crossing((0,0),(10,0),(14,-3),(14,3)) is None


def test_dataset_split_preserves_every_sample():
    dataset=Dataset(title="objects",classes=["person"],samples=[
        Sample(artifact_id=str(index),width=10,height=20) for index in range(11)
    ])
    groups=splits_for(dataset.samples,(.6,.2,.2),7)
    ids=[row.artifact_id for rows in groups.values() for row in rows]
    assert len(set(ids))==len(ids)==11
    assert [len(groups[name]) for name in ("train","val","test")]==[7,2,2]


def test_direct_task_and_session_artifact_inventory(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path,device="cpu"),serve_web=False)) as browser:
        workspace=browser.post("/api/sessions",json={"title":"Step 2"}).json()["id"]
        path=f"/api/sessions/{workspace}"
        image=BytesIO()
        Image.new("RGB",(36,18)).save(image,format="PNG")
        asset=browser.post(path+"/media?filename=sample.png",content=image.getvalue()).json()
        body={"prompt":"Metadata","tool":"media_metadata","input_ids":[asset["id"]],
              "parameters":{"artifact_id":asset["id"]}}
        response=browser.post(path+"/tasks",json=body)
        assert response.status_code==202
        assert response.json()["provider"]=="workflow"
        route=path+"/tasks/"+response.json()["id"]
        assert "event: done" in browser.get(route+"/events").text
        assert browser.get(route).json()["status"]=="completed"
        assert any(item["id"]==asset["id"] for item in browser.get(path+"/artifacts").json())
        assert len(browser.get("/api/tools").json())>=20


def test_settings_key_is_write_only(tmp_path):
    import os
    import pytest

    if os.name=="nt":
        pytest.importorskip("win32crypt")
    settings=Settings(data_dir=tmp_path)
    secret="local-fixture-key"
    body={"llm":{"base_url":"https://mock.invalid/v1","model":"fixture","api_key":secret},"vlm":{}}
    with TestClient(create_app(settings,serve_web=False)) as browser:
        rejected=browser.put("/api/settings",json={**body,"llm":{"base_url":"http://external.invalid","model":"fixture"}})
        assert rejected.status_code==422
        response=browser.put("/api/settings",json=body)
        assert response.status_code==200
        assert secret not in browser.get("/api/settings").text
        assert browser.get("/api/settings").json()["llm"]["has_key"]
        persisted=tmp_path/"studio-settings.json"
        if os.name=="nt":
            assert secret not in persisted.read_text()
        else:
            assert persisted.stat().st_mode&0o777==0o600
