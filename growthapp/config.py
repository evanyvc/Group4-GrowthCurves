"""Experimental metadata and the default Group 4 plate layout.

Everything that describes *the experiment* (as opposed to the analysis) lives
here, so that the strain-to-well mapping can be checked in one place.
"""
from __future__ import annotations

EXPERIMENT_INFO = {
    "Organism": "Saccharomyces cerevisiae",
    "Growth medium": "YPD",
    "Temperature": "30 °C",
    "Plate": "24-well plate",
    "Instrument": "Tecan Spark plate reader",
    "Measurement": "OD600 (absorbance at 600 nm)",
    "Measurement interval": "every 5 min",
    "Total duration": "20 h",
    "Shaking": "linear shaking during incubation",
    "Pre-culture": (
        "Overnight cultures → diluted to OD600 0.125 in YPD → 4 h at 30 °C with "
        "shaking → diluted to OD600 0.05 in YPD → kinetic OD600 measurement"
    ),
}

# Strain metadata. "construct" groups clones carrying the same construct.
STRAINS = {
    "G4 #1-1": {"promoter": "Synthetic", "reporter": "GFP", "type": "Construct",
                "construct": "A. Synthetic promoter – GFP", "clone": "clone 1"},
    "G4 #1-2": {"promoter": "Synthetic", "reporter": "GFP", "type": "Construct",
                "construct": "A. Synthetic promoter – GFP", "clone": "clone 2"},
    "G4 #2-1": {"promoter": "TEF", "reporter": "GFP", "type": "Construct",
                "construct": "B. TEF promoter – GFP", "clone": "clone 1"},
    "G4 #3-1": {"promoter": "Synthetic", "reporter": "RFP", "type": "Construct",
                "construct": "C. Synthetic promoter – RFP", "clone": "clone 1"},
    "G4 #4-1": {"promoter": "TEF", "reporter": "RFP", "type": "Construct",
                "construct": "D. TEF promoter – RFP", "clone": "clone 1"},
    "BY4741": {"promoter": "–", "reporter": "none", "type": "Control",
               "construct": "E. Background control BY4741", "clone": "–"},
    "YDK901-1": {"promoter": "–", "reporter": "none", "type": "Control",
                 "construct": "E. Background control YDK901-1", "clone": "–"},
}

CONTROLS = ["BY4741", "YDK901-1"]
CONSTRUCTS = ["G4 #1-1", "G4 #1-2", "G4 #2-1", "G4 #3-1", "G4 #4-1"]
STRAIN_ORDER = CONSTRUCTS + CONTROLS

# Default Group 4 well → strain mapping (from the course plate layout).
DEFAULT_LAYOUT = [
    ("A4", "G4 #1-1"),
    ("B4", "G4 #2-1"),
    ("C4", "G4 #3-1"),
    ("D4", "G4 #4-1"),
    ("D6", "G4 #1-2"),
    ("A5", "BY4741"),
    ("A6", "BY4741"),
    ("B5", "YDK901-1"),
]

# Medium-only blank well (confirmed by the group): used for background subtraction,
# not analysed as a strain.
DEFAULT_BLANK_WELLS = ("B6",)

# Colours: the validated categorical palette in its fixed order, one slot per
# strain (colour follows the strain, never its rank). Line dash (promoter) and
# marker symbol (reporter) give a second, colour-independent encoding.
STRAIN_COLORS = {
    "G4 #1-1": "#257de0",   # blue
    "G4 #2-1": "#f47230",   # orange
    "G4 #3-1": "#00b894",   # aqua
    "G4 #4-1": "#f2a600",   # yellow
    "G4 #1-2": "#ee7fac",   # magenta
    "BY4741": "#008a17",    # green
    "YDK901-1": "#6a4ce2",  # violet
}
OTHER_COLOR = "#888888"
PROMOTER_DASH = {"Synthetic": "solid", "TEF": "dash", "–": "dot"}
REPORTER_SYMBOL = {"GFP": "circle", "RFP": "square", "none": "diamond"}


def strain_info(strain: str) -> dict:
    """Metadata for a strain; unknown strains get neutral placeholders."""
    return STRAINS.get(strain, {"promoter": "?", "reporter": "?", "type": "Other",
                                "construct": "Other", "clone": "?"})


def strain_color(strain: str) -> str:
    return STRAIN_COLORS.get(strain, OTHER_COLOR)
