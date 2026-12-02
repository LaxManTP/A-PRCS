######################
## Tommy Peer
## A-PRCS
## Meerkat Risk Scorer
######################



import json
import os
from datetime import datetime

######################
## CLASS CONFIGURATION
## Easy to expand when new classes are added
######################

# Current classes from meerkat00.pt
# Expand this when person, drone, rifle are added
CLASS_CONFIG = {
    'buffalo':  {'category': 'wildlife',  'base_threat': 0.05},
    'elephant': {'category': 'wildlife',  'base_threat': 0.05},
    'rhino':    {'category': 'wildlife',  'base_threat': 0.05},
    'zebra':    {'category': 'wildlife',  'base_threat': 0.05},
    'pistol':   {'category': 'threat',    'base_threat': 0.90},
    # Add these after retraining
    # 'person':   {'category': 'threat',    'base_threat': 0.70},
    # 'drone':    {'category': 'threat',    'base_threat': 0.85},
    # 'rifle':    {'category': 'threat',    'base_threat': 0.95},
}

# Combination multipliers
# When multiple classes appear together risk scales up
COMBINATION_FLAGS = {
    frozenset(['person', 'pistol']): {'multiplier': 2.0, 'flag': 'ARMED_PERSON'},
    frozenset(['person', 'rifle']):  {'multiplier': 2.0, 'flag': 'ARMED_PERSON_RIFLE'},
    frozenset(['person', 'drone']):  {'multiplier': 1.5, 'flag': 'COORDINATED_ACTIVITY'},
    frozenset(['person', 'rhino']):  {'multiplier': 1.4, 'flag': 'PERSON_NEAR_WILDLIFE'},
    frozenset(['person', 'elephant']):{'multiplier': 1.4,'flag': 'PERSON_NEAR_WILDLIFE'},
    frozenset(['person', 'buffalo']): {'multiplier': 1.3,'flag': 'PERSON_NEAR_WILDLIFE'},
    frozenset(['person', 'zebra']):  {'multiplier': 1.3, 'flag': 'PERSON_NEAR_WILDLIFE'},
}

# Risk categories
RISK_CATEGORIES = [
    (0.9, 'CRITICAL'),
    (0.7, 'HIGH THREAT'),
    (0.5, 'ELEVATED'),
    (0.3, 'ACTIVITY DETECTED'),
    (0.0, 'CLEAR'),
]

# Logging thresholds
ACTIVITY_LOG_THRESHOLD = 0.1   # log wildlife above this confidence
THREAT_LOG_THRESHOLD   = 0.3   # log threats above this risk score

######################
## RISK SCORER CLASS
######################

class RiskScorer:
    def __init__(self, node_id='MEERKAT_01', log_dir='logs'):
        self.node_id = node_id
        self.log_dir = log_dir
        self.risk_history = []
        self.window_size = 10
        self.high_risk_threshold = 0.6
        self.reset_threshold = 0.2
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Create log files for this session
        os.makedirs(log_dir, exist_ok=True)
        self.activity_log_path = os.path.join(
            log_dir, f'activity_{self.session_id}.json'
        )
        self.threat_log_path = os.path.join(
            log_dir, f'threat_{self.session_id}.json'
        )

        # Initialize log files as empty lists
        self._init_log(self.activity_log_path)
        self._init_log(self.threat_log_path)

        print(f"[RISK SCORER] Session: {self.session_id}")
        print(f"[RISK SCORER] Activity log: {self.activity_log_path}")
        print(f"[RISK SCORER] Threat log:   {self.threat_log_path}")

    def _init_log(self, path):
        with open(path, 'w') as f:
            json.dump([], f)

    def _append_to_log(self, path, entry):
        with open(path, 'r') as f:
            log = json.load(f)
        log.append(entry)
        with open(path, 'w') as f:
            json.dump(log, f, indent=2)

    ######################
    ## SCORING LOGIC
    ######################

    def get_category(self, score):
        for threshold, category in RISK_CATEGORIES:
            if score >= threshold:
                return category
        return 'CLEAR'

    def get_combination_flags(self, detected_classes):
        flags = []
        class_set = set(detected_classes)
        for combo, config in COMBINATION_FLAGS.items():
            if combo.issubset(class_set):
                flags.append(config['flag'])
        return flags

    def get_combination_multiplier(self, detected_classes):
        class_set = set(detected_classes)
        multiplier = 1.0
        for combo, config in COMBINATION_FLAGS.items():
            if combo.issubset(class_set):
                multiplier = max(multiplier, config['multiplier'])
        return multiplier

    def score(self, detections):
        """
        Takes list of detection dicts, returns risk score 0-1
        Each detection needs: class, confidence
        """
        if not detections:
            return 0.0, [], []

        detected_classes = [d['class'] for d in detections]
        flags = self.get_combination_flags(detected_classes)
        multiplier = self.get_combination_multiplier(detected_classes)

        # Base score from highest threat detection
        base_score = 0.0
        for det in detections:
            class_name = det['class']
            config = CLASS_CONFIG.get(class_name, {'base_threat': 0.0})
            contribution = config['base_threat'] * det['confidence']
            base_score = max(base_score, contribution)

        # Apply combination multiplier
        final_score = min(base_score * multiplier, 1.0)

        return final_score, flags, detected_classes

    def update_history(self, score):
        """
        Applies temporal scaling based on recent risk history
        """
        self.risk_history.append(score)
        if len(self.risk_history) > self.window_size:
            self.risk_history.pop(0)

        avg = sum(self.risk_history) / len(self.risk_history)

        # Sustained high risk scales up
        if avg > self.high_risk_threshold:
            return min(score * 1.3, 1.0)

        # Sustained low risk resets history
        if avg < self.reset_threshold:
            self.risk_history = []

        return score

    ######################
    ## LOGGING
    ######################

    def build_report(self, detections, risk_score, flags):
        return {
            'report_id': f"{self.node_id}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            'timestamp': datetime.now().isoformat(),
            'node_id': self.node_id,
            'risk_assessment': {
                'score': round(risk_score, 3),
                'category': self.get_category(risk_score),
            },
            'combination_flags': flags,
            'detections': [
                {
                    'class': d['class'],
                    'confidence': round(d['confidence'], 3),
                    'category': CLASS_CONFIG.get(
                        d['class'], {}
                    ).get('category', 'unknown'),
                    'box': d['box']
                }
                for d in detections
            ]
        }

    def process_and_log(self, detections):
        """
        Main entry point from meerkat.py
        Scores, logs, and returns display data
        """
        # Separate wildlife and threat detections
        wildlife = [
            d for d in detections
            if CLASS_CONFIG.get(d['class'], {}).get('category') == 'wildlife'
        ]
        threats = [
            d for d in detections
            if CLASS_CONFIG.get(d['class'], {}).get('category') == 'threat'
        ]

        # Score overall risk
        raw_score, flags, _ = self.score(detections)
        final_score = self.update_history(raw_score)
        category = self.get_category(final_score)

        # Log wildlife activity
        if wildlife:
            high_conf_wildlife = [
                w for w in wildlife
                if w['confidence'] >= ACTIVITY_LOG_THRESHOLD
            ]
            if high_conf_wildlife:
                report = self.build_report(high_conf_wildlife, final_score, flags)
                self._append_to_log(self.activity_log_path, report)

        # Log threats
        if threats and final_score >= THREAT_LOG_THRESHOLD:
            report = self.build_report(threats, final_score, flags)
            self._append_to_log(self.threat_log_path, report)

        return final_score, category, flags