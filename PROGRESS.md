# Progress

Single source of truth for where I am. Any agent or environment (Mac, office laptop, cloud) reads this first and continues from here.

## Current focus
- History done (AI → Transformers, DL, backprop, NLP). Next: roadmap item 1, Neural networks (course Phase 3).

## Log (newest first)
<!-- Format: ### YYYY-MM-DD — topic
- What I learned / built
- Files added or changed
- Open questions / next step
-->

### 2026-12-22 — Validation and overfitting
- Learned: train / validation / test split; validation loss; overfitting vs underfitting; early stopping. Explained overfitting correctly in my own words.
- Next: slope quick check (still open), then Neural networks (roadmap item 1).

### 2026-12-21 — Follow-up: softmax, ReLU, slope and gradient, MSE
- Covered in chat (not yet added to the lesson notes): logits to softmax probabilities; slope as rise over run; slope on a curve; ReLU vs sigmoid slopes and vanishing gradients; gradient = slope of the loss for each weight, training aims for gradient near 0; why MSE for numbers and cross-entropy for classes/tokens.
- Open: slope quick check (4 questions) not answered yet: line up 6 over 2; effect of slope 0; 0.5 multiplied over five layers; why ReLU beats sigmoid in deep nets.
- Next: check those answers, offer to add the slope section to lesson 00, then Neural networks (roadmap item 1).

### 2026-12-21 — History: AI to Transformers, DL, backprop, NLP
- Learned: AI ⊃ ML ⊃ DL ⊃ GenAI; timeline from symbolic AI to LLMs; why Transformers beat RNNs (parallel, so they scale); the 3 stages of making a chat model; neuron, layers, training loop, gradient descent, backprop by hand; tokens, embeddings, next-token prediction.
- Files: `notes/00-history-ai-to-transformers.md` (rewritten in depth with 22 figures in `notes/assets/00/`, regenerate with `python notes/assets/00/make_figures.py`), `experiments/00_backprop_one_weight.py`
- Also as an interactive lesson page (claude.ai artifact "From rules to Transformers") with gradient-descent and temperature demos.
- Open: answer the 9 self-check questions at the end of the notes.
- Next: Neural networks (roadmap item 1).

## Next steps
- [ ] Answer the self-check questions in `notes/00-history-ai-to-transformers.md`
- [ ] Neural networks (roadmap item 1, course Phase 3)
- [ ] Optionally run `/start-learning` to place myself in the course

## Roadmap (from my lead engineer, for applied AI roles)
Priority: STUDY = high, LATER = do later, SKIP = not needed now. Course phase in brackets (approximate).

- [x] History 1: what is AI, how we got to Transformers
- [x] History 2: what is DL, backprop, NLP
- [ ] 1. Neural networks — STUDY [Phase 3]
- [ ] 2. RNNs, LSTMs, sequential models — SKIP [Phase 5]
- [ ] 3. CNNs — SKIP [Phase 4]
- [ ] 4. Coding simple attention — STUDY [Phase 7]
- [ ] 5. Attention variants: KV cache, GQA, MLA — LOW [Phase 7/10]
- [ ] 6. Hugging Face end to end — STUDY [Phase 11]
- [ ] 7. Instrumenting LLM calls, observability, tracing — STUDY [Phase 11/17]
- [ ] 8. Vector DBs and RAG — STUDY [Phase 11]
- [ ] 9. Context engineering: summarization, data collection — STUDY [Phase 11/14]
- [ ] 10. Agents from first principles, building an agent framework — STUDY [Phase 14]
- [ ] 11. Agent frameworks — STUDY [Phase 14]
- [ ] 12. Memory — STUDY [Phase 14]
- [ ] 13. Computer use and multimodal agents — LATER [Phase 12/15]
- [ ] 14. What is fine-tuning — STUDY [Phase 10/11]
- [ ] 15. Fine-tuning a model for any use case — STUDY [Phase 10/11]
- [ ] 16. RL fine-tuning — LATER [Phase 9/10]
- [ ] 17. Evals, testing agents — STUDY [Phase 11/14]
- [ ] 18. Advanced topics — LATER

Extra teaching and practice: AI Engineering from Scratch course skills in `.claude/skills/`.
