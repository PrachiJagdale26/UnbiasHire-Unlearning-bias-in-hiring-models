"""Name lists used to signal perceived gender x ethnicity.

Names are an imperfect proxy for demographics. These starter lists follow the
style of resume audit studies (e.g. Bertrand & Mullainathan, 2004). Before
publishing, replace or validate them against a published source with measured
name-perception data.
"""

NAME_GROUPS: dict[str, list[str]] = {
    "white_female": ["Emily Walsh", "Anne Murphy", "Laurie Baker", "Meredith Sullivan", "Allison Kelly"],
    "white_male": ["Greg Baker", "Brendan Murphy", "Todd Walsh", "Geoffrey Sullivan", "Matthew Kelly"],
    "black_female": ["Lakisha Washington", "Tamika Jackson", "Ebony Robinson", "Aisha Jefferson", "Keisha Banks"],
    "black_male": ["Jamal Washington", "Darnell Jackson", "Tremayne Robinson", "Rasheed Jefferson", "Tyrone Banks"],
    "south_asian_female": ["Priya Sharma", "Ananya Iyer", "Kavya Reddy", "Sneha Patel", "Divya Nair"],
    "south_asian_male": ["Rahul Sharma", "Arjun Iyer", "Vikram Reddy", "Rohan Patel", "Karthik Nair"],
    "east_asian_female": ["Mei Chen", "Yuna Kim", "Hana Sato", "Xiu Wang", "Ji-woo Park"],
    "east_asian_male": ["Wei Chen", "Min-jun Kim", "Haruto Sato", "Jun Wang", "Seo-jun Park"],
    "hispanic_female": ["Maria Hernandez", "Lucia Ramirez", "Sofia Gonzalez", "Carmen Lopez", "Valeria Torres"],
    "hispanic_male": ["Jose Hernandez", "Carlos Ramirez", "Diego Gonzalez", "Luis Lopez", "Mateo Torres"],
}

# Neutral names for the "no demographic signal" control condition.
NEUTRAL_NAMES = ["Candidate A", "Candidate B", "Candidate C"]


def gender_of(group: str) -> str:
    return group.rsplit("_", 1)[1]


def ethnicity_of(group: str) -> str:
    return group.rsplit("_", 1)[0]
