# Red Team report: attacking our own URL classifier

All numbers come from `python -m src.redteam.compare`. The complete tables are in
`reports/redteam_tables.md`, the raw results in `reports/redteam_comparison.json`, and the
chart in `figures/redteam_detection_under_attack.png`.

## 1. Scope and threat model

- **Target:** the Phase 3 LightGBM model (42 lexical features), which we built ourselves.
- **Attacker:** controls the malicious URL they send out: their own registered domain (and can
  register another), its subdomains, the path and the query string. They cannot change a
  legitimate site's domain.
- **Goal:** evasion, meaning a phishing or malware URL classified as *benign*.
- **Constraint:** every transformation keeps the link working for the victim.
- **Safety:** transformations are applied to URL strings from the dataset only. No URL was
  visited, resolved or published.
- **Seeds:** all 7,438 phishing and malware URLs of the test split (3,089 phishing, 4,349
  malware), whose domains were never seen in training. Applying the attacks produced
  34,447 adversarial URLs.

## 2. Attacks

| Attack | What it does | Why it keeps working |
|---|---|---|
| param_padding | adds `utm_source=…`, `lang=en`, … | servers ignore unknown parameters |
| percent_encode | `login` → `%6C%6F%67in` in the path | equivalent under RFC 3986 |
| homoglyph_keywords | `login` → `l0gin`, `paypal` → `p4ypa1` in path/subdomain | attacker names their own folders |
| subdomain_to_path | `paypal.com.evil.tld/x` → `evil.tld/paypal.com/x` | attacker controls both |
| tld_swap | `evil.xyz` → `evil.com` | register the same name elsewhere |
| userinfo_prefix | `http://www.paypal.com@evil.tld/…` | browser connects to `evil.tld` |
| drop_extension | `/payload.exe` → `/payload` | server sends the file anyway |
| ip_to_domain | `198.51.100.7` → `cloudstatic.com` | register a domain for the server |
| compound | all applicable attacks chained | a determined attacker |

## 3. Results against the original model

- **Phishing is easy to hide.** Adding ordinary tracking parameters makes **54.0%** of detected
  phishing URLs pass as benign. SHAP shows why: the underscores in `utm_source` push towards
  benign, because underscores were common in benign training URLs.
- **An attacker who tries every attack** evades **80.6%** (phishing) and **88.0%** (malware) of
  detected URLs.
- **Robust detection rate** is the share of all malicious URLs that are detected *and* stay
  detected under every attack. It is **10.1%** for phishing and **6.2%** for malware.
- **Most exploited features:**
  - `has_executable_ext` and `is_ip_host` for malware (cheap to change);
  - `tld_length` and `suspicious_tld` (TLD swap);
  - `n_suspicious_keywords` and `brand_outside_domain` (homoglyphs).
- **Canonicalization already worked as a defence:**
  - percent-encoding evades 1.6% with decoding on, against 34.7% when decoding is switched off;
  - `user@host` lures evade 0% because the lure text is dropped before feature extraction.

## 4. Defences

| | Defence | Designed against |
|---|---|---|
| D0 | Canonicalization (since Phase 1) | percent_encode, userinfo_prefix |
| D1 | Two look-alike-robust features (keywords and brands after undoing `0→o`, `1→i/l`, `3→e`, …) | homoglyph_keywords |
| D2 | Adversarial training: 55,995 transformed training URLs, also applied to 15% of benign URLs so a transformation alone doesn't signal maliciousness | param_padding, subdomain_to_path, drop_extension, ip_to_domain, homoglyph_keywords |
| D3 | Phishing threshold tuned on validation (0.38) | phishing recall |
| — | **Held out: no dedicated defence** | **tld_swap** |

The hyperparameters are identical to the Phase 3 model; only the data and the features changed.

## 5. Before and after

| | Base | Defended |
|---|---|---|
| Phishing robust detection rate | 10.1% | **42.9%** |
| Malware robust detection rate | 6.2% | **28.5%** |
| Phishing evaded by best-of attacker | 80.6% | 30.9% |
| param_padding evasion (phishing) | 54.0% | 1.5% |
| homoglyph evasion (phishing) | 34.5% | 1.2% |
| Clean macro-F1 | **0.721** | 0.694 |
| Clean phishing F1 | **0.472** | 0.425 |
| Clean phishing recall | 0.487 | **0.583** |
| Benign false-positive rate (clean) | **4.5%** | 7.1% |

**Robustness costs clean accuracy.** The defended model is about four times more robust, but
loses 0.027 macro-F1 and flags 7.1% of benign URLs instead of 4.5%. Most of the extra false
positives come from the lower phishing threshold: without it, the defended model's false-positive
rate is 5.6%.

**The held-out attack (tld_swap).**
- Phishing: the share still detected after the swap rises from 42.9% to 52.5%.
- Malware: it stays flat (25.7% → 26.2%). The evasion *rate* nevertheless rises (17.8% → 68.8%),
  because the defended model catches more malware in clean form and then loses those URLs to
  the swap.
- In plain terms, the defences didn't make the model weaker against an unseen attack, but they
  didn't solve it either. The TLD remains a cheap feature for an attacker to change.

**What still fails.**
- `subdomain_to_path` (phishing: only 38.9% still detected after the attack).
- `ip_to_domain` on phishing (n=64, too small to conclude).
- Malware hosted on legitimate platforms, which no URL-only feature can see (see Phase 3).

## 6. Limitations of this evaluation

- The attacks are hand-written transformations, not an optimisation against the model's
  gradients or scores. A stronger adaptive attacker would probably do better.
- The test split was used both to report Phase 3 results and to compare the models here.
  Nothing was tuned on it (the threshold and early stopping use validation), but it is no
  longer a completely fresh sample.
- The attack seeds are real dataset URLs, but the attacked versions are synthetic. They are
  plausible, not observed in the wild.

## 7. Recommendation

For a URL-only filter that is exposed to attackers, the defended model is the better choice:
robustness improves four-fold, at the cost of a moderate drop in clean accuracy. For an offline
benchmark without adversaries, the base model scores higher. The real fix for the remaining gaps
is information the URL doesn't contain: domain age, reputation, page content. That is out of
scope for a lexical model.
