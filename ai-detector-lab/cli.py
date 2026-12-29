"""python cli.py detect essay.txt     is it AI, which sentences sound like it, and how to fix them
python cli.py coach essay.txt      which sentences are generic, what to cut, what to ask yourself
python cli.py humanize essay.txt   automatic rewrite (experimental, often damages the text)

Leave out the file to pipe text in."""
import argparse
import sys


def show_detection(det, text):
    r = det.analyze(text)
    print(f"\nVerdict: {r['verdict']}   (score {r['score']:.2f}, flags at {r['threshold']:.2f})")
    if r["too_short"]:
        print(f"Only {r['words']} words, so treat this as a guess.")
    for name, p in r["heads"].items():
        print(f"  {name:<15} {'#' * round(p * 20):<20} {p:.2f}")
    print(f"  perplexity {r['perplexity']:.1f} | burstiness {r['burstiness']:.2f} | curvature {r['curvature']:.2f}")
    if any(r["tampering"].values()):
        print(f"  Tampering signs: {r['tampering']}")
    if r["words"] < 20 or r["score"] < r["threshold"]:
        return
    from lab.spots import find_spots

    print("\nWhat sounds most like AI, strongest first:")
    for n, spot in enumerate(find_spots(det, text), 1):
        print(f"\n{n}. {spot.sentence}")
        for why, fix in spot.tips:
            print(f"   Why: {why}\n   Fix: {fix}")
    print("\nThese are pointers, not proof: people write sentences like these too.")


def show_rewrite(det, text, small_edits):
    from lab.humanizer import Humanizer

    writer = None
    if not small_edits:
        from lab.paraphraser import Paraphraser

        writer = Paraphraser()
    r = Humanizer(det, paraphraser=writer).rewrite(text)
    print(r.text)
    print(f"\nMini detector score {r.before:.2f} -> {r.after:.2f} (flags at {det.threshold:.2f}), "
          f"{r.changed:.0%} of words changed\nEdits: {'; '.join(r.edits) or 'none'}", file=sys.stderr)


def show_advice(det, text, edit):
    from lab.coach import Coach, apply

    paragraphs, notes = Coach().review(text)
    if not notes:
        print("No generic sentences found.")
        return
    changes = {}
    for n, note in enumerate(notes, 1):
        print(f"\n{n}. {note.sentence}")
        print("   CUT? Nothing in it is specific to you, and the text should work without it." if note.action == "cut"
              else f"   ASK YOURSELF: {note.question}")
        if edit:
            new = input("   Type a new sentence, c to cut, or Enter to keep: ").strip()
            if new:
                changes[note.paragraph, note.position] = "" if new.lower() == "c" else new
        elif note.action == "cut":
            changes[note.paragraph, note.position] = ""
    if not changes:
        return
    after = apply(paragraphs, changes)
    if not after:
        print("\nThat would cut everything, so nothing was changed.")
        return
    before_score, after_score = det.score([" ".join(t.split()) for t in (apply(paragraphs, {}), after)])
    print(f"\n--- {'Your new version' if edit else 'With only the suggested cuts'} ---\n\n{after}\n")
    print(f"Mini detector score {before_score:.2f} -> {after_score:.2f} (flags at {det.threshold:.2f}). "
          "GPTZero and ZeroGPT can disagree.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["detect", "coach", "humanize"])
    ap.add_argument("file", nargs="?", help="text file; reads standard input if omitted")
    ap.add_argument("--edit", action="store_true", help="coach: go through the notes one by one and type your changes")
    ap.add_argument("--small-edits", action="store_true",
                    help="humanize: skip the paraphrasing model (faster, much weaker)")
    args = ap.parse_args()
    if args.edit and not args.file:
        raise SystemExit("--edit needs a file, because your typing goes to standard input.")
    text = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
    if not text.strip():
        raise SystemExit("No text given.")

    from lab.detector import Detector

    det = Detector()
    if args.command == "detect":
        show_detection(det, text)
    elif args.command == "coach":
        show_advice(det, text, args.edit)
    else:
        show_rewrite(det, text, args.small_edits)


if __name__ == "__main__":
    main()
