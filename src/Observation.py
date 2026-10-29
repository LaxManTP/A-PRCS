######################
## Tommy Peer
## A-PRCS
## Observation Schema
######################

from enum import IntEnum, IntFlag
from dataclasses import dataclass, field

class DetectClass(IntFlag):
    NONE = 0

    # v1
    BUFFALO = 1 << 0
    ELEPHANT = 1 << 1
    RHINO = 1 << 2
    ZEBRA = 1 << 3
    FIREARM = 1 << 4 # pistols in first version, add long guns later

    # Reserved for next additions
    PERSON = 1 << 5

    # Reserved for later addition
    VEHICLE = 1 << 6
    # 1 << 7 being free means the field can be kept to one byte


SCHEMA_VERSION = 1


WILDLIFE = DetectClass.BUFFALO | DetectClass.ELEPHANT | DetectClass.RHINO | DetectClass.ZEBRA
THREAT = DetectClass.FIREARM | DetectClass.PERSON | DetectClass.VEHICLE
ARMED_PERSON = DetectClass.PERSON | DetectClass.FIREARM


class RiskCategory(IntEnum):
    CLEAR = 0
    ACTIVITY = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


RISK_THRESHOLDS = (
    (0.90, RiskCategory.CRITICAL),
    (0.70, RiskCategory.HIGH),
    (0.50, RiskCategory.MEDIUM),
    (0.20, RiskCategory.ACTIVITY),
    (0.00, RiskCategory.CLEAR),
) # biggest jump is from low-medium since that is when non wildlife is observed


def categoryForScore(score):
    """Compares score to the thresholds to place it in a category"""
    for threshold, category in RISK_THRESHOLDS:
        if score >= threshold:
            return category
    return RiskCategory.CLEAR


"""Observation over Scene so it detects in intervals compiled into an event"""

MAX_COUNT = 255 # 0-255 for a byte

@dataclass
class Observation:
    nodeId: int
    seq: int
    timestamp: int
    peakCounts: dict = field(default_factory=dict)
    riskScore: float = 0.0
    riskCategory: RiskCategory = None

    schemaVersion: int = SCHEMA_VERSION

    classes: DetectClass = field(init = False, default = DetectClass.NONE)

    """regulator"""
    def __post_init__(self):
        normalized = {}
        for key, count in self.peakCounts.items():
            member = key if isinstance(key, DetectClass) else DetectClass(key)
            count = int(count)
            if count <= 0:
                continue
            normalized[member] = min(count, MAX_COUNT)
        self.peakCounts = normalized

        self.classes = DetectClass.NONE
        for member in self.peakCounts:
            self.classes |= member

        if self.riskCategory is None:
            self.riskCategory = categoryForScore(self.riskScore)
        self.riskCategory = RiskCategory(self.riskCategory)

        self.validate()

    """valid range checks"""
    def validate(self):
        if not 0 <= self.nodeId <= 0xFF:
            raise ValueError(f"nodeId {self.nodeId} outside uint8 range")
        if not 0 <= self.seq <= 0xFFFF:
            raise ValueError(f"seq {self.seq} outside uint16 range")
        if not 0 <= self.timestamp <= 0xFFFFFFFF:
            raise ValueError(f"timestamp {self.timestamp} outside uint32 range")
        if not 0.0 <= self.riskScore <= 1.0:
            raise ValueError(f"riskScore {self.riskScore} outside 0.0-1.0")

        if not 0.0 <= float(self.riskScore) <= 1.0:
            raise ValueError(f"riskScore {self.riskScore} outside 0.0-1.0")
        self.riskScore = snapScore(self.riskScore)

        if self.riskCategory is None:
            self.riskCategory = categoryForScore(self.riskScore)
        self.riskCategory = RiskCategory(self.riskCategory)
        return True


SCORE_STEPS = 255

def quantizeScore(score):
    """Float 0.0-1.0 -> int 0-255 & Rounding from half up"""
    clamped = min(max(float(score), 0.0), 1.0)
    return int(clamped * SCORE_STEPS + 0.5)

def dequantizeScore(quantized):
    """Int 0-255 -> float 0.0-1.0."""
    return min(max(int(quantized), 0), SCORE_STEPS) / SCORE_STEPS

def snapScore(score):
    """Float -> nearest representable float"""
    return dequantizeScore(quantizeScore(score))


"""predicates for simple logic"""

def has(self, classes):
    """True if ALL given classes are present"""
    return self.classes & classes == classes

def hasAny(self, classes):
    """True if ANY of the given classes are present"""
    return bool(self.classes & classes)

def countOf(self, detectClass):
    return self.peakCounts.get(detectClass, 0)

@property
def isArmedPerson(self):
    return self.has(ARMED_PERSON)

@property
def totalCount(self):
    return sum(self.peakCounts.values())

@property
def classNames(self):
    return [c.name for c in DetectClass if c and self.classes & c]


""" dict round trip for replay logging """

def toDict(self):
    return {
        'schemaVersion': self.schemaVersion,
        'nodeId': self.nodeId,
        'seq': self.seq,
        'timestamp': self.timestamp,
        'peakCounts': {c.name: n for c, n in self.peakCounts.items()},
        'countBits': {int(c): n for c, n in self.peakCounts.items()},
        'riskScore': self.riskScore,
        'riskCategory': self.riskCategory.name,
    }

@classmethod
def fromDict(cls, data):
    if 'countBits' in data:
        counts = {int(k): v for k, v in data['countBits'].items()}
    else:
        counts = {}
        for name, value in data.get('peakCounts', {}).items():
            member = getattr(DetectClass, name, None)
            if member is None:
                raise ValueError(f"Unknown class name: {name!r}")
            counts[member] = value

    category = data.get('riskCategory')
    if isinstance(category, str):
        category = RiskCategory[category]

    return cls(
        nodeId=data['nodeId'],
        seq=data['seq'],
        timestamp=data['timestamp'],
        peakCounts=counts,
        riskScore=data['riskScore'],
        riskCategory=category,
        schemaVersion=data.get('schemaVersion', SCHEMA_VERSION),
    )


"""string output formatting"""
def __str__(self):
    parts = '+'.join(
        f"{c.name}x{n}" for c, n in sorted(
            self.peakCounts.items(), key=lambda kv: int(kv[0])
        )
    ) or 'clear'
    return (f"[{self.nodeId:03d}#{self.seq:05d}] {self.riskCategory.name:<8} "
            f"{self.riskScore:.2f} | {parts}")