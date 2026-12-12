LABELS = [
    "CAUSES_DRIVERS",
    "WATER_QUALITY",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "GENERAL_BACKGROUND"
]

LABEL2ID = {
    label: index
    for index, label in enumerate(LABELS)
}

ID2LABEL = {
    index: label
    for index, label in enumerate(LABELS)
}