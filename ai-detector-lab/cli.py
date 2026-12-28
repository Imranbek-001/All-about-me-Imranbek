"""python cli.py detect essay.txt   |   python cli.py humanize essay.txt   (or pipe text in)"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["detect", "humanize"])
    ap.add_argument("file", nargs="?", help="text file; reads standard input if omitted")
    ap.add_argument("--small-edits", action="store_true",
                    help="humanize without the paraphrasing model (faster, much weaker)")
    args = ap.parse_args()
    text = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
    if not text.strip():
        raise SystemExit("No text given.")

    from lab.detector import Detector

    det = Detector()
    if args.command == "detect":
        r = det.analyze(text)
        print(f"\nVerdict: {r['verdict']}   (score {r['score']:.2f}, flags at {r['threshold']:.2f})")
        if r["too_short"]:
            print(f"Only {r['words']} words, so treat this as a guess.")
        for name, p in r["heads"].items():
            print(f"  {name:<15} {'#' * round(p * 20):<20} {p:.2f}")
        print(f"  perplexity {r['perplexity']:.1f} | burstiness {r['burstiness']:.2f} | curvature {r['curvature']:.2f}")
        if any(r["tampering"].values()):
            print(f"  Tampering signs: {r['tampering']}")
        print("\nBy sentence (higher = more AI-like):")
        for s, p in r["sentences"]:
            print(f"  {p:.2f}  {s}")
    else:
        from lab.humanizer import Humanizer

        writer = None
        if not args.small_edits:
            from lab.paraphraser import Paraphraser

            writer = Paraphraser()
        r = Humanizer(det, paraphraser=writer).rewrite(text)
        print(r.text)
        print(f"\nMini detector score {r.before:.2f} -> {r.after:.2f} (flags at {det.threshold:.2f}), "
              f"{r.changed:.0%} of words changed\nEdits: {'; '.join(r.edits) or 'none'}", file=sys.stderr)


if __name__ == "__main__":
    main()
