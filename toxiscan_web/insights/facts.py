"""Facts about the ToxiScan corpus and study that the Data Story states in prose.

Every value is copied from docs/RESEARCH_REPORT.md (section 4, "Dataset and preprocessing") and carries that reference.
Nothing here is computed from raw data (the raw data is not part of this repository), and nothing is estimated.
insights/tests/test_facts.py checks each number against the report text, so a change to the report shows up as a failing test.
"""

SOURCE = "docs/RESEARCH_REPORT.md, section 4"
CORPUS = "ToxiScan corpus, Mendeley Data DOI 10.17632/23dp3t88vk.1 (CC BY 4.0)"

RAW_ROWS = 10234
RETAINED = 10158
EXCLUDED = 76
TOXIC = 5075
NON_TOXIC = 5083
SPLIT = {"Train": 7092, "Validation": 1532, "Test (held-out)": 1534}

# (reason, pairs)
EXCLUSIONS = [
    ("Redundant exact copy (kept the first)", 51),
    ("Conflicting-label duplicate group (11 groups, quarantined)", 22),
    ("Contradictory annotation (toxic label and Non-Toxic = 1)", 2),
    ("Unlabelled", 1),
]

# Category counts among the 10,158 retained pairs, in the project's category order.
CATEGORY_COUNTS = {
    "Vulgar-based": 1560, "Religious-Hostility": 714, "Troll-based": 998, "Insult-based": 1793, "Loathe-based": 1394,
    "Threat-based": 1004, "Race-based": 615, "Sexual-based": 1523, "Political-Chaos": 947,
}

LEAKAGE_GROUPS = 9959
GROUPS_WITH_SEVERAL_PAIRS = 155
PAIRS_IN_THOSE_GROUPS = 354
ROW_ORDER_BALANCED_ACCURACY = 0.892
ROW_ORDER_ROC_AUC = 0.969
WORD_COUNT_CORRELATION = 0.9999

# Short strings the test checks for in the report (kept next to the numbers they protect).
EXPECTED_IN_REPORT = [
    "10,234", "10,158", "76", "5,075", "5,083", "7,092", "1,532", "1,534", "9,959", "354", "0.892", "0.969", "0.9999",
    "1,560", "714", "998", "1,793", "1,394", "1,004", "1,523", "947", "615",
]
