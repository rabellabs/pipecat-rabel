#
# Copyright (c) 2026, Rabel Labs Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ENG-64, the code audit's P4, the other two speech-start frames, `_on_final`'s early reply, an error status that is not a
number and a NaN min_chance (bell-research Bell/BELL_CODE_AUDIT_2026-11-22/FINDINGS.md, "Sorted, 28 November 2026")."""

import math

import pytest
from pipecat.frames.frames import UserStartedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMUserAggregatorParams
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_rabel import RabelBellUserTurnStopStrategy

from .common import FINAL, GUESS, H1, H2, bell, eager, ends, final, interim, one_turn, replies, run, start, stop
from .standin import StandIn


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 10**400], ids=["nan", "inf", "-inf", "huge"])
async def test_min_chance_not_finite_is_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        RabelBellUserTurnStopStrategy(api_key="k", min_chance=bad)


@pytest.mark.parametrize("status", [[400], {"a": 1}, "400", None, True])
async def test_an_error_status_that_is_not_an_integer_never_raises(status):
    s = RabelBellUserTurnStopStrategy(api_key="k")
    wait = s._on_refusal({"type": "error", "status": status, "error": "x"}, 1)
    assert isinstance(wait, float) and wait > 0        # not a stop: Bell is retried on the back-off


async def test_a_stop_status_still_stops():
    s = RabelBellUserTurnStopStrategy(api_key="k")
    assert s._on_refusal({"type": "error", "status": 401, "error": "bad_key"}, 1) is None


async def _run_with_stop_timeout(strategies, frames, timeout_s):
    context = LLMContext()
    params = LLMUserAggregatorParams(user_turn_strategies=strategies, user_turn_stop_timeout=timeout_s)
    user = LLMUserAggregator(context, params=params)
    down, up = await run_test(Pipeline([user]), frames_to_send=frames)
    return down, up, context


async def test_p4_a_turn_pipecat_ended_without_a_final_is_ended_at_the_next_turns_start():
    # Pipecat's stop timeout ends the first turn: no final transcript ever comes for it. Before, Bell's turn stayed open
    # and the second turn's words were sent into it, learned and reported as one turn with the first's
    async with StandIn() as api:
        s = bell(api.url)
        frames = [SleepFrame(0.3), start(), interim(H1), interim(H2), stop(), SleepFrame(1.0),
                  start(), interim("and my"), SleepFrame(0.1), final("And my card."), stop(), SleepFrame(0.2)]
        await _run_with_stop_timeout(s, frames, 0.4)
    got = [m["text"] for m in ends(api)]
    assert got == [H2, "And my card."], got
    heard_after_first_end = [m["text"] for conv in api.received for m in conv[[x.get("type") for x in conv].index("end_of_turn") + 1:]
                             if m.get("type") == "heard"]
    assert heard_after_first_end == ["and my"]


async def test_p4_a_final_after_pipecats_stop_still_ends_its_own_turn():
    # the common order for some speech-to-texts: Pipecat's stop first, the final just after. Bell's turn ends on the
    # final, as before, not on the heard words
    async with StandIn() as api:
        s = bell(api.url)
        frames = [SleepFrame(0.3), start(), interim(H1), interim(H2), SleepFrame(0.1), final(FINAL), stop(),
                  SleepFrame(0.2)]
        await run(s, frames)
    assert [m["text"] for m in ends(api)] == [FINAL]


async def test_a_mid_turn_user_started_speaking_frame_takes_bells_reply():
    # Bell's early reply runs on its guess; the caller goes on, and the speech-to-text's own speech start (not the VAD's)
    # resumes Pipecat's turn, which voids that reply. Flux's early end of turn on the same words is then started, not
    # held back as if Bell's reply still ran
    async with StandIn(guesses={H2: GUESS}) as api:
        s = bell(api.url)
        frames = one_turn()
        frames[5:5] = [UserStartedSpeakingFrame(), eager("I would like to reset my password.")]
        down, up, context = await run(s, frames)
    assert s.bell.stats.eager_held_back == 0
    assert (True, "I would like to reset my password.") in replies(down)


async def test_a_mid_turn_final_leaves_bells_early_reply_in_place():
    # a speech-to-text that commits a final mid-turn: before, the final cleared the early reply under way, so the
    # speech-to-text's own early end of turn on the guess's words was started again beside Bell's
    async with StandIn(guesses={H2: GUESS}) as api:
        s = bell(api.url)
        frames = [SleepFrame(0.3), start(), interim(H1), interim(H2), SleepFrame(0.2), final("I would like to reset"),
                  eager("I would like to reset my password."), SleepFrame(0.1), final("my password."), stop(),
                  SleepFrame(0.2)]
        down, up, context = await run(s, frames)
    assert s.bell.stats.eager_held_back == 1
    assert [r for r in replies(down) if r[0]] == [(True, GUESS)]
