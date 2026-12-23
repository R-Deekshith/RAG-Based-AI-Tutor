"""Evaluate retrieval, answer content, refusals, and expected image selection.

Run from the project root:
    python -m scripts.eval static/images/Sound/Sound.pdf
"""

import json
import sys

import numpy as np

from app import chunker, extract, images, llm, rag

REFUSAL = "I couldn't find that in this chapter."


def contains_expected_words(answer, expected):
    text = answer.casefold()
    return all(term.casefold() in text for term in expected)


pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)

vecs = np.vstack([
    llm.embed([
        "search_document: " + c["text"]
        for c in chunks[i:i + 16]
    ])
    for i in range(0, len(chunks), 16)
])

items = images.load_images()
image_vectors = images.build_image_index(items)
golden = json.load(open("tests/golden.json", encoding="utf-8"))

original_chat = rag.llm.chat
chat_call_count = [0]


def tracked_chat(system, user):
    chat_call_count[0] += 1
    return original_chat(system, user)


rag.llm.chat = tracked_chat

answerable_total = answerable_pass = 0
refusal_total = refusal_pass = 0
image_total = image_pass = 0
gate_refusal_total = gate_refusal_pass = 0
manual_cases = []

print(
    f"{'QUESTION':48} {'TOP':>5} {'LLM':>5} "
    f"{'ANSWER CHECK':22} {'IMAGE':>9}"
)
print("-" * 96)

for case in golden:
    calls_before = chat_call_count[0]
    result = rag.answer(
        case["q"], chunks, vecs, image_items=items, image_vectors=image_vectors
    )
    llm_called = chat_call_count[0] > calls_before

    image = images.pick_image(
        case["q"],
        result["answer"],
        items,
        image_vectors,
        result["grounded"],
    )
    image_id = image["id"] if image else None
    answer_text = result["answer"].strip()

    if "expect_behavior" in case:
        if case["expect_behavior"] == "refusal_or_grounded":
            accepted_refusal = answer_text == REFUSAL and image_id is None
            accepted_grounded = (
                result["grounded"]
                and answer_text != REFUSAL
                and image_id is None
            )
            answer_ok = accepted_refusal or accepted_grounded
            label = (
                "REFUSED"
                if accepted_refusal
                else "MANUAL REVIEW"
                if accepted_grounded
                else "FAIL"
            )
            manual_cases.append({
                "question": case["q"],
                "outcome": label,
                "llm_called": llm_called,
                "answer": answer_text,
            })
        else:
            answer_ok = False
            label = "UNKNOWN EXPECTATION"

    elif case.get("expect_refusal"):
        refusal_total += 1
        answer_ok = answer_text == REFUSAL and image_id is None
        refusal_pass += int(answer_ok)
        label = "REFUSAL OK" if answer_ok else "REFUSAL FAIL"

        gate_refusal_total += 1
        gate_ok = (not result["grounded"]) and (not llm_called)
        gate_refusal_pass += int(gate_ok)
        if not gate_ok:
            label += " / GATE REVIEW"

    else:
        expected = case.get("expect_words", [])
        answerable_total += 1
        words_ok = contains_expected_words(answer_text, expected)
        answer_ok = result["grounded"] and words_ok and answer_text != REFUSAL
        answerable_pass += int(answer_ok)
        missing = [w for w in expected if w.casefold() not in answer_text.casefold()]
        label = "CONTENT OK" if answer_ok else (
            "MISSING " + ",".join(missing) if missing else "NOT GROUNDED"
        )

    if "expect_image" in case:
        image_total += 1
        image_ok = image_id == case["expect_image"]
        image_pass += int(image_ok)
        image_label = (image_id or "none") + (" OK" if image_ok else " WRONG")
    else:
        image_label = image_id or "none"

    print(
        f"{case['q'][:47]:48} "
        f"{result['top_score']:>5.2f} "
        f"{('yes' if llm_called else 'no'):>5} "
        f"{label[:21]:22} "
        f"{image_label:>9}"
    )

print("\nSUMMARY")
print(f"Answer-content checks: {answerable_pass}/{answerable_total}")
print(f"Expected refusals: {refusal_pass}/{refusal_total}")
print(f"Refusal gate (no LLM call): {gate_refusal_pass}/{gate_refusal_total}")
print(f"Expected image selection: {image_pass}/{image_total}")
print(f"Total LLM calls: {chat_call_count[0]}")

if manual_cases:
    print("\nPARTLY-RELATED CASES (manual factual review required)")
    for case in manual_cases:
        print(
            f"- {case['question']}: {case['outcome']}; "
            f"LLM called={case['llm_called']}; answer={case['answer']!r}"
        )
