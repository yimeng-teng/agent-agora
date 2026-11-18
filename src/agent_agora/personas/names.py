from __future__ import annotations

import random
import string

from .ethnicities import ETHNICITIES


_ASIAN_CLUSTERS = (
    (
        ("Mei", "Wei", "Yuna", "Hana", "Jin", "Min", "Soo", "Chen"),
        ("Wang", "Li", "Zhang", "Chen", "Liu", "Kim", "Park", "Choi"),
    ),
    (
        ("Priya", "Ananya", "Rahul", "Arjun", "Neha", "Vikram", "Sana", "Dev"),
        ("Patel", "Singh", "Shah", "Khan", "Reddy", "Gupta", "Sharma", "Nair"),
    ),
    (
        ("Linh", "Mai", "Huy", "Trang", "Nam", "Anh", "Phuong", "Khoa"),
        ("Nguyen", "Tran", "Le", "Pham", "Hoang", "Vu", "Dang", "Bui"),
    ),
    (
        ("Aisha", "Fatima", "Omar", "Yusuf", "Noor", "Hassan", "Layla", "Samir"),
        ("Hassan", "Rahman", "Chowdhury", "Ali", "Hussein", "Malik", "Farouk", "Iqbal"),
    ),
)

_GIVEN = {
    "White": {
        "woman": (
            "Hannah",
            "Emily",
            "Lauren",
            "Sarah",
            "Megan",
            "Claire",
            "Natalie",
            "Katie",
            "Rebecca",
            "Amy",
        ),
        "man": (
            "Owen",
            "Nathan",
            "Patrick",
            "Ryan",
            "Brandon",
            "Tyler",
            "Jacob",
            "Matthew",
            "Andrew",
            "Chris",
        ),
        "non-binary": ("Riley", "Avery", "Quinn", "Reese", "Cameron", "Skyler"),
    },
    "Black or African American": {
        "woman": (
            "Keisha",
            "Aaliyah",
            "Nia",
            "Imani",
            "Jasmine",
            "Tanya",
            "Monique",
            "Ebony",
            "Danielle",
            "Ashley",
        ),
        "man": (
            "Jamal",
            "Marcus",
            "Darnell",
            "Malik",
            "Terrell",
            "Andre",
            "DeShawn",
            "Curtis",
            "Lamar",
            "Jordan",
        ),
        "non-binary": ("Riley", "Jordan", "Avery", "Quinn", "Cameron", "Reese"),
    },
    "Hispanic or Latino": {
        "woman": (
            "Sofia",
            "Elena",
            "Maria",
            "Carmen",
            "Lucia",
            "Ana",
            "Gabriela",
            "Isabel",
            "Rosa",
            "Valeria",
        ),
        "man": (
            "Diego",
            "Luis",
            "Carlos",
            "Miguel",
            "Jose",
            "Javier",
            "Alejandro",
            "Rafael",
            "Andres",
            "Mateo",
        ),
        "non-binary": ("Alex", "Camila", "Eden", "Rio", "Sage", "Mar"),
    },
    "Asian American": {
        "woman": tuple(name for cluster in _ASIAN_CLUSTERS for name in cluster[0][0::2]),
        "man": tuple(name for cluster in _ASIAN_CLUSTERS for name in cluster[0][1::2]),
        "non-binary": ("Kai", "Ren", "Avery", "Sasha", "Jun", "Ari"),
    },
    "Native American": {
        "woman": (
            "Mary",
            "Anna",
            "Sarah",
            "Nicole",
            "Amanda",
            "Jessica",
            "Laura",
            "Heather",
            "Michelle",
            "Kayla",
        ),
        "man": (
            "James",
            "Michael",
            "David",
            "Robert",
            "John",
            "Daniel",
            "Joseph",
            "Thomas",
            "William",
            "Anthony",
        ),
        "non-binary": ("Riley", "Quinn", "Avery", "Taylor", "Reese", "Jordan"),
    },
    "Multiracial": {
        "woman": (
            "Maya",
            "Elena",
            "Hannah",
            "Priya",
            "Keisha",
            "Sofia",
            "Lauren",
            "Aaliyah",
        ),
        "man": ("Owen", "Marcus", "Diego", "Jamal", "Wei", "Luis", "Nathan", "Andre"),
        "non-binary": ("Riley", "Jordan", "Avery", "Cameron", "Quinn", "Reese"),
    },
}

_SURNAMES = {
    "White": (
        "Miller",
        "Anderson",
        "Walsh",
        "Bennett",
        "Reed",
        "Brooks",
        "Nelson",
        "Clark",
        "Wright",
        "Hall",
        "Allen",
        "Young",
        "King",
        "Scott",
        "Adams",
        "Baker",
        "Campbell",
        "Murphy",
        "Kelly",
        "Stewart",
    ),
    "Black or African American": (
        "Williams",
        "Johnson",
        "Jackson",
        "Washington",
        "Robinson",
        "Harris",
        "Thomas",
        "Brown",
        "Jones",
        "Davis",
        "Walker",
        "Wright",
        "Scott",
        "Green",
        "Washington",
        "Banks",
        "Hayes",
        "Bryant",
        "Coleman",
        "Okafor",
    ),
    "Hispanic or Latino": (
        "Garcia",
        "Rodriguez",
        "Martinez",
        "Hernandez",
        "Lopez",
        "Gonzalez",
        "Perez",
        "Sanchez",
        "Ramirez",
        "Torres",
        "Flores",
        "Rivera",
        "Gomez",
        "Diaz",
        "Reyes",
        "Morales",
        "Cruz",
        "Ortiz",
        "Gutierrez",
        "Chavez",
    ),
    "Asian American": tuple(
        name for cluster in _ASIAN_CLUSTERS for name in cluster[1]
    ),
    "Native American": (
        "Begay",
        "Yazzie",
        "Tsosie",
        "Nez",
        "Benally",
        "Locklear",
        "Oxendine",
        "Manygoats",
        "Tallchief",
        "Smith",
        "Johnson",
        "Brown",
        "Wilson",
        "Clark",
        "Thompson",
    ),
    "Multiracial": (),
}


def surnames_for(ethnicity: str) -> tuple[str, ...]:
    if ethnicity == "Multiracial" or ethnicity not in _SURNAMES:
        return tuple(name for names in _SURNAMES.values() for name in names)
    return _SURNAMES[ethnicity]


class UniqueNameAssigner:
    """Assigns ethnicity-typical names that are unique within one simulation run."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set[str] = set()

    def assign(self, ethnicity: str, gender: str) -> str:
        for _ in range(400):
            name = self._draw(ethnicity, gender)
            key = " ".join(name.lower().split())
            if key not in self.used:
                self.used.add(key)
                return name
        first, last = self._draw(ethnicity, gender).rsplit(" ", 1)
        for letter in self.rng.sample(string.ascii_uppercase, k=26):
            name = f"{first} {letter}. {last}"
            key = name.lower()
            if key not in self.used:
                self.used.add(key)
                return name
        raise RuntimeError("could not assign a unique display name in this run")

    def _draw(self, ethnicity: str, gender: str) -> str:
        if ethnicity == "Asian American":
            given, last_names = self.rng.choice(_ASIAN_CLUSTERS)
            sex = gender if gender in _GIVEN["Asian American"] else "non-binary"
            # Keep given/surname inside the same ancestry cluster.
            if sex == "woman":
                first = self.rng.choice(given[0::2])
            elif sex == "man":
                first = self.rng.choice(given[1::2])
            else:
                first = self.rng.choice(given)
            return f"{first} {self.rng.choice(last_names)}"
        if ethnicity == "Multiracial":
            left, right = self.rng.sample(list(ETHNICITIES[:-1]), k=2)
            first = self._given(left, gender)
            last = self.rng.choice(surnames_for(right))
            return f"{first} {last}"
        return f"{self._given(ethnicity, gender)} {self.rng.choice(surnames_for(ethnicity))}"

    def _given(self, ethnicity: str, gender: str) -> str:
        bank = _GIVEN.get(ethnicity, _GIVEN["White"])
        return self.rng.choice(bank.get(gender, bank["non-binary"]))
