"""Command line interface for the core first build (Section 1.4).

All six extensions are off.  Unsupported requests and requests of an off
extension are refused with a named error and nonzero exit before any answer.
A loud check of Section 3.4 prints the named error to stderr and no answer to
stdout, exiting nonzero.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answers import AnswerKind
from .checkpoints import answer_checkpoint
from .coverage import answer, prove
from .errors import (ExtensionOffError, LoudCheckError, NamedRequestError,
                     WaterwhiteError)
from .listing import build_listing
from .rebuild import build_report, restart_points
from .requests import (ExtensionConfig, make_withdraw_request, parse_selector,
                       refuse_ban, refuse_flagged)
from .store import Store


def _emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser():
    ap = argparse.ArgumentParser(prog="waterwhite")
    ap.add_argument("--store", required=True, help="path to the SQLite evidence store")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("answer", help="answer one artifact or checkpoint")
    a.add_argument("--withdraw", help="source name to withdraw")
    a.add_argument("--selector", default=None, help="member:/file:/folder:/list: selector (list requires a non-empty JSON list)")
    a.add_argument("--artifact", help="artifact instance id or registered alias")
    a.add_argument("--checkpoint", help="checkpoint id")
    a.add_argument("--ban", help="content to ban (content-ban extension off)")
    a.add_argument("--flagged", help="flagged-record file (flagged-records extension off)")

    p = sub.add_parser("prove", help="run coverage.prove for one artifact")
    p.add_argument("--withdraw", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--selector", default=None)

    l = sub.add_parser("listing", help="listing under a withdrawal")
    l.add_argument("--withdraw", required=True)
    l.add_argument("--selector", default=None)

    r = sub.add_parser("report", help="rebuild report for a withdrawal")
    r.add_argument("--withdraw", required=True)
    r.add_argument("--selector", default=None)
    r.add_argument("--run", action="append", default=None)

    s = sub.add_parser("restart", help="restart points for a withdrawal")
    s.add_argument("--withdraw", required=True)
    s.add_argument("--run", default=None)
    s.add_argument("--checkpoint", action="append", default=None)
    return ap


def _run(args) -> int:
    ext = ExtensionConfig()  # all six extensions off in the core first build
    store = Store(args.store, create=False)
    try:
        if args.cmd in ("answer",):
            if getattr(args, "ban", None) is not None:
                refuse_ban(ext)
            if getattr(args, "flagged", None) is not None:
                refuse_flagged(ext)
            if not args.withdraw:
                raise NamedRequestError("a withdrawal source is required",
                                        code="unsupported_selector")
            req = make_withdraw_request(store, args.withdraw, args.selector)
            if args.checkpoint:
                ans = answer_checkpoint(store, args.checkpoint, req, ext)
            else:
                if not args.artifact:
                    raise NamedRequestError("--artifact or --checkpoint required",
                                            code="unsupported_selector")
                aid = store.resolve(args.artifact) or args.artifact
                ans = answer(store, aid, req, ext)
            _emit(ans.to_dict())
            return 0
        if args.cmd == "prove":
            req = make_withdraw_request(store, args.withdraw, args.selector)
            aid = store.resolve(args.artifact) or args.artifact
            res = prove(store, aid, req, ext)
            if hasattr(res, "artifact_id"):
                _emit({
                    "artifact": res.artifact_id,
                    "proof": True,
                    "conditions": res.conditions_checked,
                    "scope": res.scope,
                    "harness_log_entries": res.harness_log_entries,
                    "notes": res.notes,
                })
            else:
                _emit({"proof": False, "failing_link": res})
            return 0
        if args.cmd == "listing":
            req = make_withdraw_request(store, args.withdraw, args.selector)
            _emit(build_listing(store, req, ext))
            return 0
        if args.cmd == "report":
            req = make_withdraw_request(store, args.withdraw, args.selector)
            ckpts = None
            if args.run:
                ckpts = []
                for rid in args.run:
                    ckpts.extend([
                        r["checkpoint_id"] for r in store.conn.execute(
                            "SELECT checkpoint_id FROM checkpoints WHERE run_id=? ORDER BY step",
                            (rid,),
                        )
                    ])
            _emit(build_report(store, req, ext, run_checkpoints=ckpts))
            return 0
        if args.cmd == "restart":
            req = make_withdraw_request(store, args.withdraw)
            _emit(restart_points(store, req, ext, run_id=args.run,
                                 checkpoint_ids=args.checkpoint))
            return 0
        return 2
    except LoudCheckError as e:
        print(json.dumps(e.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 3
    except NamedRequestError as e:
        print(json.dumps(e.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 2
    except WaterwhiteError as e:
        print(json.dumps(e.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        store.close()


def main(argv=None):
    args = build_parser().parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
