#!/bin/bash
# pd_remote.sh <prefill|decode> '<shell command>' (driver): run a command on a PD node and print its output.
# PD_REMOTE (pd.env): ssh (PD_SSH_PREFILL / PD_SSH_DECODE), ssm (PD_SSM_REGION, PD_SSM_PREFILL / PD_SSM_DECODE instance
# ids; AWS-RunShellScript, runs as root) or local (both roles on this machine, tests). TMO: timeout in seconds (1800);
# every mode is bounded by it (ssm: + 120 s for the poll; a failed send-command or a poll past the deadline exits non-zero).
# Guard: an rm with an absolute path outside /mnt/nvme/dsv41* and /tmp/ is refused unless PD_ALLOW_RM=<that path> (a
# stray "rm -f /dev/null" in a remote command once took a node's /dev/null with it).
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh || exit 2
NODE=${1:?prefill or decode}; shift; CMD="$*"
python3 - "$CMD" <<'PYEOF' || { echo "pd_remote.sh: REFUSED (rm outside the allowlist; PD_ALLOW_RM=<path> overrides)" >&2; exit 2; }
import os, re, sys
cmd = sys.argv[1]; allow = [a for a in os.environ.get("PD_ALLOW_RM", "").split(":") if a]
bad = []
for m in re.finditer(r"(?:^|[;&|(`\s])(?:sudo\s+)?rm\s+([^;&|)`\n]*)", cmd):
    for arg in m.group(1).split():
        if arg.startswith("-") or arg.startswith("2>") or arg.startswith(">"):
            continue
        a = arg.strip("'\"")
        if not a.startswith("/"):
            continue
        ok = (re.match(r"^/mnt/nvme/dsv41[^/]*(/|$)", a) or (a.startswith("/tmp/") and len(a) > 5)) and ".." not in a
        if not ok and a not in allow:
            bad.append(a)
if bad:
    print("pd_remote.sh: refusing rm of " + " ".join(bad), file=sys.stderr); sys.exit(1)
PYEOF
case $NODE in prefill) H=${PD_SSH_PREFILL:-}; I=${PD_SSM_PREFILL:-} ;; decode) H=${PD_SSH_DECODE:-}; I=${PD_SSM_DECODE:-} ;; *) echo "node: prefill | decode" >&2; exit 2 ;; esac
case ${PD_REMOTE:-ssh} in
  ssh) pd_require PD_SSH_$(echo $NODE | tr a-z A-Z) || exit 2 ;;
  ssm) pd_require PD_SSM_REGION PD_SSM_$(echo $NODE | tr a-z A-Z) || exit 2 ;;
esac
case ${PD_REMOTE:-ssh} in
  local) timeout ${TMO:-1800} bash -lc "$CMD" ;;
  ssh) timeout ${TMO:-1800} ssh -o BatchMode=yes $H "bash -lc $(printf '%q' "$CMD")" ;;
  ssm)
    J=$(mktemp); python3 -c "import json,shlex,sys;json.dump({'commands':['bash -lc '+shlex.quote(sys.argv[1])],'executionTimeout':[sys.argv[3]]},open(sys.argv[2],'w'))" "$CMD" $J ${TMO:-1800}
    # the region is PD_SSM_REGION, passed explicitly: an AWS_REGION / AWS_DEFAULT_REGION the driver exports for other
    # purposes must not redirect these calls
    ID=$(aws ssm send-command --region "$PD_SSM_REGION" --instance-ids $I --document-name AWS-RunShellScript --parameters file://$J --query Command.CommandId --output text)
    [ -n "$ID" ] && [ "$ID" != None ] || { echo "pd_remote.sh: ssm send-command to $NODE ($I, region $PD_SSM_REGION) failed" >&2; rm -f $J; exit 2; }
    t_end=$(( $(date +%s) + ${TMO:-1800} + 120 )); S=Pending
    while :; do
      sleep 3; S=$(aws ssm get-command-invocation --region "$PD_SSM_REGION" --instance-id $I --command-id $ID --query Status --output text 2>/dev/null || echo Pending)
      case $S in Success|Failed|TimedOut|Cancelled) break;; esac
      if [ $(date +%s) -ge $t_end ]; then
        echo "pd_remote.sh: ssm command $ID on $NODE still $S after $(( ${TMO:-1800} + 120 )) s; giving up" >&2; rm -f $J; exit 3
      fi
    done
    aws ssm get-command-invocation --region "$PD_SSM_REGION" --instance-id $I --command-id $ID --query '[StandardOutputContent,StandardErrorContent]' --output text
    rm -f $J; [ "$S" = Success ] ;;
  *) echo "PD_REMOTE: ssh | ssm | local" >&2; exit 2 ;;
esac
