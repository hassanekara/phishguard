## Clean test set (85,767 URLs)

| | base | defended (no threshold) | defended |
|---|---|---|---|
| Macro-F1 | 0.721 | 0.698 | 0.694 |
| Phishing F1 | 0.472 | 0.433 | 0.425 |
| Phishing recall | 0.487 | 0.497 | 0.583 |
| Malware F1 | 0.646 | 0.610 | 0.609 |
| Benign false-positive rate | 4.5% | 5.6% | 7.1% |
| Single-URL latency (median) | 14.78 ms | 14.82 ms | 14.85 ms |

## Robustness (7,438 phishing + malware test URLs)

| | base | defended (no threshold) | defended |
|---|---|---|---|
| phishing: detected, clean | 52.1% | 53.5% | 62.1% |
| phishing: evaded by best-of attacker | 80.6% | 34.2% | 30.9% |
| **phishing: robust detection rate** | **10.1%** | **35.2%** | **42.9%** |
| malware: detected, clean | 52.3% | 63.4% | 66.6% |
| malware: evaded by best-of attacker | 88.0% | 59.4% | 57.2% |
| **malware: robust detection rate** | **6.2%** | **25.7%** | **28.5%** |

## Evasion rate per attack (share of detected URLs that become 'benign')

| attack | n phishing | phishing: base | phishing: defended (no threshold) | phishing: defended | n malware | malware: base | malware: defended (no threshold) | malware: defended |
|---|---|---|---|---|---|---|---|---|
| param_padding | 3,089 | 54.0% | 2.2% | 1.5% | 4,349 | 5.1% | 3.9% | 4.3% |
| percent_encode | 2,810 | 3.5% | 4.5% | 3.6% | 4,119 | 0.3% | 4.4% | 7.7% |
| userinfo_prefix | 3,089 | 0.0% | 0.0% | 0.0% | 4,348 | 0.0% | 0.0% | 0.0% |
| subdomain_to_path | 1,040 | 65.9% | 37.2% | 36.2% | 540 | 22.2% | 55.7% | 66.7% |
| compound | 2,513 | 72.0% | 17.6% | 15.2% | 3,111 | 80.1% | 47.5% | 44.1% |
| tld_swap | 1,262 | 38.0% | 35.3% | 32.0% | 748 | 17.8% | 68.0% | 68.8% |
| homoglyph_keywords | 1,168 | 34.5% | 1.5% | 1.2% | 106 | 10.3% | 0.0% | 0.0% |
| drop_extension | 1 | 100.0% | 100.0% | 100.0% | 310 | 48.1% | 39.7% | 38.1% |
| ip_to_domain | 64 | 76.6% | 62.5% | 51.6% | 1,780 | 59.2% | 12.8% | 12.5% |

## Benign false-positive rate after harmless transformations

| transformation | base | defended (no threshold) | defended |
|---|---|---|---|
| clean | 4.2% | 5.5% | 7.3% |
| param_padding | 12.0% | 13.1% | 16.5% |
| percent_encode | 4.9% | 5.5% | 7.4% |
| tld_swap | 4.0% | 4.6% | 7.0% |
| subdomain_to_path | 3.4% | 5.8% | 7.5% |

## Ablation: percent-encoding attack with and without canonicalization decoding

| | base | defended (no threshold) | defended |
|---|---|---|---|
| evasion, decoding on | 1.6% | 4.5% | 6.1% |
| evasion, decoding off | 34.7% | 28.8% | 29.4% |
