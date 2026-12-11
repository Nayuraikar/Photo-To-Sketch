# Independent metric analysis

The available independent target-domain evidence is the paired CUFS experiment (188 filename-ID matched pairs), not the 250-image FFHQ EdgeSSIM evaluation. SSIM/PSNR/MAE against a source photograph quantify source fidelity and are not sketch-realism measures. Paired-sketch SSIM/PSNR/MAE require verified photo-sketch pairing. LPIPS-AlexNet is a learned feature distance against paired sketches (lower is closer), but does not equal human realism. FID/KID compare feature distributions and do not preserve pair identity; their reference protocol and sample count must accompany each value. Canny/Sobel structural scores measure edge agreement, not semantics.

| Metric | Meaning / preferred direction | Reference requirement | Available protocol / n | Limitation |
|---|---|---|---|---|
| SSIM | local structural similarity; higher | paired image | CUFS grayscale paired sketch and source image, 188 | source score is not realism; alignment matters |
| PSNR | pixel error in dB; higher | paired image | CUFS ablation CSV, 188 where present | highly sensitive to alignment/tone; not realism |
| MAE | average absolute pixel error; lower | paired image | Per-image final results where recorded | source-photo MAE is circular for source-guided PEP |
| LPIPS | learned AlexNet feature distance; lower | paired reference | LPIPS 0.1 AlexNet, CUFS 188 | model-domain bias; not human preference |
| FID | Inception feature Gaussian distance; lower | reference distribution | different FFHQ/CUFS reports; see protocol manifest | biased/unstable at small n; implementation emitted warnings |
| KID | polynomial-kernel feature MMD; lower | reference distribution | 50 subsets of 100 at n=188; n=18 full-size subsets | n=18 subset SD near zero is not population certainty |
| Canny/Sobel SSIM | edge-map structure; higher | source or paired sketch, explicitly named | legacy 250 FFHQ central-crop Canny and CUFS ablation definitions | no semantic mask; definition varies by report |

PEP guided filtering uses the source photo as guide and LAB histogram matching uses the source photo as distribution reference (`revision/ablation/circularity_analysis.md`). Those operations can improve photo-referenced PSNR/MAE/edge agreement by construction. For sketch claims, report paired-sketch metrics and distribution measures separately. The CUFS results show full PEP increases photo Canny SSIM .6395→.8681 while paired-sketch SSIM decreases .6045→.5733 and LPIPS worsens .1913→.3095. No human realism study or suitable validated sketch-specific learned metric was run.
