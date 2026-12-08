# cv_stats.awk: counts for one Common Voice locale folder. Run it through cv_stats.sh.
# Plain POSIX awk (works with gawk and mawk) under LC_ALL=C. Input files are passed with role=NAME before each one.
# The Common Voice 27.0 TSV files use LF line endings; a trailing CR is stripped anyway in case a copy has CRLF.
# A clip "has Odia text" if its sentence holds a character from U+0B00..U+0B7F (UTF-8 bytes E0 AC xx or E0 AD xx).
# Clips without it (27.0: 22 'other' clips whose text was lost and reads only '?' and '|') are left out of the usable
# counts.

function hrs(x) { return sprintf("%.2f", x / 3600000) }

# The k largest values of the one-dimensional array arr, largest first.
function topvals(arr, k,    i, best, bk, key, out, taken) {
  out = ""
  for (i = 1; i <= k; i++) {
    best = -1; bk = ""
    for (key in arr) if (!(key in taken) && arr[key] > best) { best = arr[key]; bk = key }
    if (bk == "") break
    taken[bk] = 1
    out = out (out == "" ? "" : ", ") best
  }
  return out
}

# Clip counts of the k speakers with most clips in role r, largest first.
function topk(r, k,    i, best, bk, key, a, out, taken) {
  out = ""
  for (i = 1; i <= k; i++) {
    best = -1; bk = ""
    for (key in spk) {
      split(key, a, SUBSEP)
      if (a[1] != r || (key in taken)) continue
      if (spk[key] > best) { best = spk[key]; bk = key }
    }
    if (bk == "") break
    taken[bk] = 1
    out = out (out == "" ? "" : ", ") best
  }
  return out
}

BEGIN { FS = "\t"; nsplits = split("train dev test validated invalidated other", SPLITS, " ") }

{ sub(/\r$/, "") }

role == "dur" {
  if (FNR == 1) next                    # header: clip, duration[ms]
  dur[$1] = $2 + 0; ndur++; msdur += $2
  next
}

role == "disk" { disk[$0] = 1; ndisk++; next }

FNR == 1 { next }                       # header of a clip TSV

{
  r = role; c = $1; p = $2; s = $3
  n[r]++
  if ((r, p) in seenpath) duppath[r]++
  seenpath[r, p] = 1
  if (p in dur) {
    d = dur[p]; ms[r] += d
    if (!(r in mn) || d < mn[r]) mn[r] = d
    if (d > mx[r]) mx[r] = d
  } else nodur[r]++
  if (!(p in disk)) nodisk[r]++
  if (!((r, c) in spk)) { spk[r, c] = 0; nspk[r]++ }
  spk[r, c]++
  if (!((r, s) in snt)) { snt[r, s] = 1; nsnt[r]++ }
  hasodia = ($4 ~ /\340\254|\340\255/)
  if (!hasodia) noodia[r]++
  if (r == "train" || r == "dev" || r == "test") insplit[p] = r
  if (r == "validated" || r == "other") { kind[p] = r; cli[p] = c; sid[p] = s; down[p] = $7 + 0; odia[p] = hasodia }
}

END {
  printf "All clips in clip_durations.tsv: %d clips, %s h. Audio files on disk: %d.\n\n", ndur, hrs(msdur), ndisk

  print "| File | Clips | Hours | Speakers | Sentences | Min s | Mean s | Max s | Missing audio | Missing duration | Duplicate rows | No Odia text |"
  print "|---|---|---|---|---|---|---|---|---|---|---|---|"
  for (i = 1; i <= nsplits; i++) {
    r = SPLITS[i]
    printf "| %s | %d | %s | %d | %d | %.1f | %.1f | %.1f | %d | %d | %d | %d |\n", r, n[r], hrs(ms[r]), nspk[r], nsnt[r], mn[r] / 1000, (n[r] ? ms[r] / n[r] / 1000 : 0), mx[r] / 1000, nodisk[r], nodur[r], duppath[r], noodia[r]
  }

  # Speakers across all clip buckets
  for (key in spk) {
    split(key, a, SUBSEP)
    if (a[1] == "validated" || a[1] == "invalidated" || a[1] == "other") allspk[a[2]] = 1
  }
  nall = 0; for (key in allspk) nall++
  printf "\nSpeakers in validated + invalidated + other: %d.\n", nall

  # Overlap between the official splits
  for (key in spk) {
    split(key, a, SUBSEP)
    if (a[1] == "train") { if (("dev", a[2]) in spk) ovs["train-dev"]++; if (("test", a[2]) in spk) ovs["train-test"]++ }
    if (a[1] == "dev" && (("test", a[2]) in spk)) ovs["dev-test"]++
  }
  for (key in snt) {
    split(key, a, SUBSEP)
    if (a[1] == "train") { if (("dev", a[2]) in snt) ovt["train-dev"]++; if (("test", a[2]) in snt) ovt["train-test"]++ }
    if (a[1] == "dev" && (("test", a[2]) in snt)) ovt["dev-test"]++
  }
  printf "\nShared speakers (client_id): train-dev %d, train-test %d, dev-test %d.\n", ovs["train-dev"], ovs["train-test"], ovs["dev-test"]
  printf "Shared sentences (sentence_id): train-dev %d, train-test %d, dev-test %d.\n", ovt["train-dev"], ovt["train-test"], ovt["dev-test"]

  # Are all split clips validated?
  notval = 0; for (p in insplit) if (!(p in kind) || kind[p] != "validated") notval++
  printf "Split clips that are not in validated.tsv: %d.\n", notval

  # Clips outside the official splits that could be added to training without leaking dev/test
  for (p in kind) {
    if (p in insplit) continue
    k = kind[p]
    heldspk = (("dev", cli[p]) in spk) || (("test", cli[p]) in spk)
    heldsnt = (("dev", sid[p]) in snt) || (("test", sid[p]) in snt)
    xn[k]++; xms[k] += dur[p]
    if (heldspk) xspk[k]++
    if (heldsnt) xsnt[k]++
    if (!odia[p]) xlost[k]++
    if (!heldspk && !heldsnt && odia[p]) { xok[k]++; xokms[k] += dur[p] }
  }
  print ""
  print "| Bucket outside the splits | Clips | Hours | From a dev/test speaker | With a dev/test sentence | No Odia text | Usable for training (none of these) | Usable hours |"
  print "|---|---|---|---|---|---|---|---|"
  printf "| validated, not in train/dev/test | %d | %s | %d | %d | %d | %d | %s |\n", xn["validated"], hrs(xms["validated"]), xspk["validated"], xsnt["validated"], xlost["validated"], xok["validated"], hrs(xokms["validated"])
  printf "| other (not yet validated) | %d | %s | %d | %d | %d | %d | %s |\n", xn["other"], hrs(xms["other"]), xspk["other"], xsnt["other"], xlost["other"], xok["other"], hrs(xokms["other"])

  # Pool if only the official test split is held out: every validated or other clip with Odia text
  # that is not a test clip, not from a test speaker and not a recording of a test sentence.
  for (p in kind) {
    if ((p in insplit) && insplit[p] == "test") continue
    if ((("test", cli[p]) in spk) || (("test", sid[p]) in snt)) continue
    k = kind[p]
    if (!odia[p]) { plost[k]++; continue }
    pn[k]++; pms[k] += dur[p]
    if (!((k, cli[p]) in pspk)) { pspk[k, cli[p]] = 1; npspk[k]++ }
    if (!(cli[p] in pall)) { pall[cli[p]] = 0; npall++ }
    pall[cli[p]]++
    if (k == "other" && down[p] == 0) { pn0++; pms0 += dur[p] }
  }
  print ""
  print "| Pool if only the official test is held out | Clips | Hours | Speakers |"
  print "|---|---|---|---|"
  printf "| validated (includes train and dev) | %d | %s | %d |\n", pn["validated"], hrs(pms["validated"]), npspk["validated"]
  printf "| other (not yet validated) | %d | %s | %d |\n", pn["other"], hrs(pms["other"]), npspk["other"]
  printf "| other with no down-votes | %d | %s | - |\n", pn0, hrs(pms0)
  printf "| validated + other | %d | %s | %d |\n", pn["validated"] + pn["other"], hrs(pms["validated"] + pms["other"]), npall
  printf "\nLeft out of the pool for having no Odia text: validated %d, other %d.\n", plost["validated"], plost["other"]
  printf "Pool clips per speaker, 8 largest: %s.\n", topvals(pall, 8)

  print ""
  print "Clips of the 5 speakers with most clips:"
  for (i = 1; i <= nsplits; i++) {
    r = SPLITS[i]
    printf "- %s: %s (of %d)\n", r, topk(r, 5), n[r]
  }
}
