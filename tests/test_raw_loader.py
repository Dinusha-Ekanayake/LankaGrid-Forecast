import json

import pytest

from lankagrid.data import raw_loader


def plant(pid, name="Asia Power", etype="Oil (IPP)", capacity=30, lat=0):
    return {"id": pid, "name": name, "capacityData": capacity, "locationX": lat,
            "powerPlantComplex": {"name": "IPP Other", "energyType": {"name": etype}}}


def write_snapshot(tmp_path, plants):
    folder = tmp_path / raw_loader.PLANTS_DIR
    folder.mkdir(parents=True)
    (folder / "snapshot_2026-12-05.json").write_text(json.dumps({"data": plants}), encoding="utf-8")


def test_load_plants_keeps_one_row_when_metadata_repeats_a_plant(tmp_path):
    # PUCSL lists plant 38 twice, differing only in coordinates. A repeated id would
    # duplicate every daily row of that plant when the metadata is joined on.
    write_snapshot(tmp_path, [plant(38, lat=6.95), plant(38, lat=0), plant(10, "Victoria", "Major Hydro", 210)])
    plants = raw_loader.load_plants(tmp_path)
    assert plants["plant_id"].is_unique and len(plants) == 2


def test_load_plants_rejects_repeated_id_with_conflicting_details(tmp_path):
    write_snapshot(tmp_path, [plant(38), plant(38, capacity=60)])
    with pytest.raises(ValueError):
        raw_loader.load_plants(tmp_path)
