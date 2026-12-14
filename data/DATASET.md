# Classification datasets

The supplied archives are `linear.npz`, `xor.npz`, and `circles.npz`. Each contains
`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, and `y_test`.

Each archive has 6,000 training examples, 2,000 validation examples, and 1,000 test
examples. Feature arrays have shape `(n, 2)` and dtype `float64`, with one example
per row. Label arrays have shape `(n,)` and dtype `int64`, with values in `{0, 1}`.
Class counts need not be exactly balanced.

The arrays are raw inputs. Fit standardization on training data only, and apply
the resulting transformation to validation/test data. For a handcrafted feature
map, first construct the requested features from the raw coordinates, then fit
the standardizer on the mapped training data. A constant feature uses scale 1.

The test split is supplied for reproducibility but must remain unused until all
choices are frozen. The preview shows training examples only.

Load with `d = np.load('data/linear.npz', allow_pickle=False)`.
Run `python load_data.py` to validate the supplied archives. Run
`python generate_data.py --output-dir regenerated` to regenerate a separate copy.
The manifest records array shapes, dtypes, and SHA256 hashes, together with the
seeds and software versions used for reproducibility.
