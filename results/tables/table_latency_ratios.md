| comparison                                |    median |       min |       max |   blocks_s3litenet_slower |   blocks |
|:------------------------------------------|----------:|----------:|----------:|--------------------------:|---------:|
| S3LiteNet / Compact MLP (p50)             | 1.98567   | 1.81034   | 2.26357   |                        50 |       50 |
| S3LiteNet / MLP (p50)                     | 1.98019   | 1.4416    | 2.12364   |                        50 |       50 |
| S3LiteNet / Param-matched MLP (p50)       | 1.97107   | 1.74733   | 2.1791    |                        50 |       50 |
| S3LiteNet / S3LiteNet+ (companding) (p50) | 0.799684  | 0.751796  | 0.87299   |                         0 |       50 |
| S3LiteNet / TabNet (p50)                  | 0.0531798 | 0.0501755 | 0.0574482 |                         0 |       50 |
| S3LiteNet thresholded / soft (p50)        | 1.21284   | 1.04668   | 1.38277   |                        50 |       50 |
| Compact MLP INT8 / float32 (p50)          | 4.5015    | 4.06406   | 5.13943   |                       nan |       50 |
| MLP INT8 / float32 (p50)                  | 4.38716   | 3.10663   | 5.43145   |                       nan |       50 |
| Param-matched MLP INT8 / float32 (p50)    | 4.49315   | 4.13519   | 4.90308   |                       nan |       50 |
| S3LiteNet INT8 / float32 (p50)            | 2.84667   | 2.13759   | 3.08226   |                       nan |       50 |
