import os
import xml.etree.ElementTree as ET

from go2_behavior.bt_core import Action, Blackboard, Condition, Fallback, NodeStatus, Sequence


def test_bt_sequence_and_fallback_semantics():
    bb = Blackboard({'flag': False, 'log': []})

    def act_a(b: Blackboard) -> NodeStatus:
        b.get('log').append('A')
        return NodeStatus.RUNNING

    def act_b(b: Blackboard) -> NodeStatus:
        b.get('log').append('B')
        return NodeStatus.SUCCESS

    tree = Fallback(
        'Root',
        [
            Sequence('Guarded', [Condition('Check', lambda b: bool(b.get('flag'))), Action('A', act_a)]),
            Action('B', act_b),
        ],
    )

    assert tree.tick(bb) == NodeStatus.SUCCESS
    assert bb.get('log') == ['B']

    bb.set('flag', True)
    bb.set('log', [])
    assert tree.tick(bb) == NodeStatus.RUNNING
    assert bb.get('log') == ['A']


def test_tracking_bt_xml_is_valid_and_complete():
    xml_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 'config', 'tracking_bt.xml'
    )
    tree = ET.parse(xml_path)
    root = tree.getroot()
    assert root.tag == 'root'
    bt = root.find('BehaviorTree')
    assert bt is not None
    ids = {elem.attrib.get('ID') for elem in bt.iter() if 'ID' in elem.attrib}
    expected = {
        'IsEstopActive',
        'EnterEstop',
        'IsFaultActive',
        'HoldFault',
        'HasStopRequest',
        'StopAndUnlock',
        'IsPausedOrPauseRequested',
        'HoldPaused',
        'HasActiveGoal',
        'TrackVisibleTarget',
        'OccludedPredict',
        'SearchTarget',
        'SafetyHoldWait',
        'SearchTimeout',
        'IdleAction',
    }
    assert expected.issubset(ids)
