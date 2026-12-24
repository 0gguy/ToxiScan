"""Fixed facts shared by the application. The category order is the project's authoritative one
(toxiscan_inference/artifacts/data/label_definitions.json); a test keeps the two in step."""

CATEGORY_ORDER = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based",
                  "Threat-based", "Race-based", "Sexual-based", "Political-Chaos"]

# Statuses that mean "the application could not get an answer from a model" (as opposed to a model refusing a text).
APPLICATION_FAILURE_STATUSES = {"model_disabled", "model_unavailable", "error"}
