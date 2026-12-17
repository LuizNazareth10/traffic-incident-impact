from incident_impact.silver import SITE, parse_record, site_speed

SPEED = b"""<siteMeasurements><measurementSiteReference id="RWS01_A" version="1"/>\
<measurementTimeDefault>2026-11-06T07:00:00Z</measurementTimeDefault>\
<vehicleFlowRate>600</vehicleFlowRate><averageVehicleSpeed><speed>100</speed></averageVehicleSpeed>\
<vehicleFlowRate>1200</vehicleFlowRate><averageVehicleSpeed><speed>70</speed></averageVehicleSpeed>\
<vehicleFlowRate>0</vehicleFlowRate><averageVehicleSpeed><speed>-1</speed></averageVehicleSpeed>\
</siteMeasurements>"""


def test_speed_is_weighted_by_the_flow_of_each_lane():
    m = SITE.search(SPEED)
    assert m.group(1) == b"RWS01_A"
    speed, flow, missing, total = site_speed(m.group(3))
    assert speed == 80
    assert (flow, missing, total) == (1800, 1, 3)


def test_vehicle_count_is_preferred_when_it_is_published():
    body = (
        b"<vehicleFlowRate>600</vehicleFlowRate>"
        b'<averageVehicleSpeed numberOfInputValuesUsed="1"><speed>50</speed></averageVehicleSpeed>'
        b"<vehicleFlowRate>60</vehicleFlowRate>"
        b'<averageVehicleSpeed numberOfInputValuesUsed="3"><speed>90</speed></averageVehicleSpeed>'
    )
    assert site_speed(body)[0] == 80


def test_record_fields():
    r = parse_record(
        '<sit:situationRecord xsi:type="sit:VehicleObstruction" id="NDW_1" version="2">'
        "<sit:situationRecordCreationTime>2026-11-06T07:00:30Z</sit:situationRecordCreationTime>"
        '<com:sourceName><com:values><com:value lang="nl">NDW</com:value></com:values>'
        "</com:sourceName><com:overallStartTime>2026-11-06T07:00:00Z</com:overallStartTime>"
        "<loc:latitude>52.1</loc:latitude><loc:longitude>4.9</loc:longitude>"
        "<loc:bearing>90</loc:bearing><loc:carriageway>mainCarriageway</loc:carriageway>"
        "<sit:vehicleObstructionType>brokenDownVehicle</sit:vehicleObstructionType>"
        "</sit:situationRecord>"
    )
    assert (r["type"], r["version"], r["source"]) == ("VehicleObstruction", 2, "NDW")
    assert (r["lat"], r["lon"], r["bearing"]) == (52.1, 4.9, 90)
    assert r["subtype"] == "brokenDownVehicle"
    assert r["evidence"] is None
