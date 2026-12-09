from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.db.models import StyleFeedback, get_db
from backend.app.services.bandit import REWARD_MAP, EpsilonGreedyBandit

router = APIRouter(tags=["Recommendations & RL"])
bandit = EpsilonGreedyBandit(epsilon=0.15, state_path="outputs/bandit_state.json")


class FeedbackRequest(BaseModel):
    job_id: Optional[str] = None
    style: str
    event: str  # download | share | like | regenerate


@router.post("/feedback")
def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)):
    if payload.event not in REWARD_MAP:
        raise HTTPException(400, f"Invalid event '{payload.event}'. Use: {list(REWARD_MAP)}")
    try:
        arm = bandit.update(payload.style, payload.event)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    row = StyleFeedback(
        job_id=payload.job_id,
        style=payload.style,
        event=payload.event,
        reward=REWARD_MAP[payload.event],
    )
    db.add(row)
    db.commit()

    return {
        "style": payload.style,
        "event": payload.event,
        "reward": REWARD_MAP[payload.event],
        "updated_q_value": round(arm.q_value, 4),
        "total_pulls": arm.pulls,
    }


@router.get("/recommendations")
def get_recommendations():
    chosen, policy = bandit.select_style()
    return {
        "recommended_style": chosen,
        "policy_mode": policy,
        "rankings": bandit.ranked_recommendations(),
    }