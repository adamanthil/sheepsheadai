"""The update's view of collected play, free of any network: turning an
episode's raw events into buffer records, generalized advantage
estimation, the buffer's episode segments, and padding ragged sequences
into a batch.
"""

import numpy as np
import torch

from sheepshead.game import TRUMP


def episode_records(events: list, action_size: int, action_mask) -> list[dict]:
    """One episode's events as the records the update reads, in order:
    the done flag on the last action, dense action masks
    (``action_mask(valid_actions, action_size)``) and search targets,
    and every optional label filled with its default.

    Each event must be one of:
      - Observation:
          {
            'kind': 'observation',
            'state': dict,
          }
      - Action:
          {
            'kind': 'action',
            'state': dict,
            'action': int (1-indexed),
            'log_prob': float,
            'value': float,
            'valid_actions': set[int],
            'reward': float,
            'win_label': float (optional),
            'final_return_label': float (optional),
            'seen_trump_mask_label': list[int] (optional; length len(TRUMP)),
            'unseen_trump_higher_than_hand_label': float (optional; 0/1),
          }
    """
    records: list[dict] = []
    # Identify last action index to set done flag
    last_action_idx = -1
    for idx, ev in enumerate(events):
        if ev.get("kind") == "action":
            last_action_idx = idx

    for idx, ev in enumerate(events):
        if ev.get("kind") == "action":
            seen_mask = ev.get("seen_trump_mask_label") or [0] * len(TRUMP)
            unseen_higher = float(
                ev.get("unseen_trump_higher_than_hand_label", 0.0) or 0.0
            )
            mask = action_mask(ev["valid_actions"], action_size)
            # CE teacher target (CE_Teacher_Design §2): the emission
            # ships a distribution over sorted(valid_actions); densify
            # to action_size here (zeros off the legal set) so the
            # update path consumes one fixed-width tensor. A missing or
            # length-mismatched target hardens the row to unlabeled —
            # an all-zero target would otherwise contribute a silent
            # zero CE loss while still counting as labeled (the
            # attempt-5a disarm mode, Search_Teacher_Design §10.3).
            raw_target = ev.get("search_target")
            sorted_valid = sorted(ev["valid_actions"])
            has_search_target = (
                bool(ev.get("has_search_target", False))
                and raw_target is not None
                and len(raw_target) == len(sorted_valid)
            )
            search_target = [0.0] * action_size
            if has_search_target and raw_target is not None:
                for action_id, prob in zip(sorted_valid, raw_target):
                    search_target[action_id - 1] = float(prob)
            record = {
                "kind": "action",
                "state": ev["state"],
                "mask": mask,
                "action": int(ev["action"]) - 1,
                "reward": float(ev["reward"]),
                "value": float(ev["value"]),
                "log_prob": float(ev["log_prob"]),
                "player_id": ev.get("player_id"),
                "done": (idx == last_action_idx),
                "win": float(ev.get("win_label", 0.0) or 0.0),
                "final_return": float(ev.get("final_return_label", 0.0) or 0.0),
                "secret_partner": float(ev.get("secret_partner_label", 0.0) or 0.0),
                "points_rel": [float(x) for x in (ev.get("points_label") or [0.0] * 5)],
                "seen_trump_mask": [float(x) for x in seen_mask],
                "unseen_trump_higher_than_hand": float(unseen_higher),
                "has_search_target": has_search_target,
                "search_target": search_target,
            }
            # Oracle mode: full-information observation captured at
            # decision time, consumed by _fill_oracle_values(). Only added
            # when collected so limited-mode events stay byte-identical.
            if "oracle_state" in ev:
                record["oracle_state"] = ev["oracle_state"]
            records.append(record)
        else:
            # Observation: mask = all ones by default
            mask = torch.ones(action_size, dtype=torch.bool)
            record = {
                "kind": "observation",
                "state": ev["state"],
                "mask": mask,
                "player_id": ev.get("player_id"),
            }
            # Kept whenever collection provided it, None included: an
            # oracle that reads no post-trick frames stores None here,
            # and dropping the key would make the event look uncollected.
            if "oracle_state" in ev:
                record["oracle_state"] = ev["oracle_state"]
            records.append(record)
    return records


def gae_1d(rewards, values, dones, gamma, gae_lambda):
    """Plain GAE (Schulman et al. 2016) over aligned 1-D arrays.

    ``values``/``dones`` carry one trailing bootstrap element beyond
    ``rewards``. Returns (advantages, lambda-returns)."""
    advantages = np.zeros_like(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages[t] = gae
    returns = advantages + values[:-1]
    return advantages, returns


def episode_segments(events: list, kinds: list[str]) -> list[tuple[int, int]]:
    """The (first, last) event index of each stored episode stream: a
    stream ends at the action marked done, and any events after the last
    done action form a final open segment."""
    segments: list[tuple[int, int]] = []
    ev_idxs = list(range(len(events)))
    if not ev_idxs:
        return segments

    action_ev_idxs = [i for i in ev_idxs if kinds[i] == "action"]
    if not action_ev_idxs:
        return segments

    dones = [events[i]["done"] for i in action_ev_idxs]
    start = ev_idxs[0]
    a_ptr = 0
    for i in ev_idxs:
        if kinds[i] == "action":
            if dones[a_ptr]:
                segments.append((start, i))
                start = i + 1
            a_ptr += 1
    if start <= ev_idxs[-1]:
        segments.append((start, ev_idxs[-1]))
    return segments


def pad_to_bt(lst, lengths, fill):
    """Stack per-sequence tensors of ragged length into (B, T, ...),
    padding each to the longest with ``fill``."""
    T = max(lengths)
    out = []
    for i, tlen in enumerate(lengths):
        pad = T - tlen
        if pad > 0:
            pad_shape = list(lst[i].shape)
            pad_shape[0] = pad
            pad_tensor = torch.full(
                pad_shape,
                fill,
                device=lst[i].device,
                dtype=lst[i].dtype,
            )
            out.append(torch.cat([lst[i], pad_tensor], dim=0))
        else:
            out.append(lst[i])
    return torch.stack(out, dim=0)
