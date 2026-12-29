extends DTDATools

class_name DTDALogReg
## Tells two classes apart, labelled 0 and 1, and says how sure it is.
##
## [method predict] answers the class, [method predict_proba] the probability of class 1. The
## columns are scaled inside.

var m: int = 0
var n: int = 0
var rate: float
var iterations: int
var W
var b
var X
var Y
var scaler

## [param learning_rate] is the size of a step of the descent, [param n_iters] how many are taken.
## Too few of them, or too small, keep the probabilities close to 0.5.
func _init(learning_rate: float = 0.1, n_iters: int = 1000) -> void:
	rate = learning_rate
	iterations = n_iters

# one round of the descent, on the weights the work is holding rather than the ones the model is
# still answering with
func _update_weights(work: Dictionary) -> void:
	var rows = work["X"]
	var a = _sigmoid(rows, work["W"], work["b"])

	# gradients
	var tmp = _substract_arrays(a, _transpose_simple_array(work["Y"]))
	var dotW = _dot_product(_transpose_array(rows), tmp)
	var dW = _divide_array_coef(dotW, work["m"])
	var dB = _sum_array(tmp) / float(work["m"])

	# update
	var dWrate = _multiply_array_coef(dW, rate)
	work["W"] = _substract_arrays(work["W"], dWrate)
	work["b"] = work["b"] - (rate * dB)

## Starts the same training as [method fit], to be taken one slice at a time with [method
## DTDATools.fit_step]. Answers false when the data cannot be used.
func fit_begin(newX, newY) -> bool:
	# the rows are weighed before a single field is written: a fit that took them as they came would
	# leave a working model holding a nan, or half rewritten by a raise in the middle
	if not _check_matrix(newX, "DTDALogReg"):
		return false
	if not _check_labels(newX, newY, "DTDALogReg"):
		return false
	# the descent computes with the label itself, so it has to be a number
	if not _check_number_array(newY, "DTDALogReg", "labels"):
		return false
	# the slice is one round of the descent, and the rounds run on their own copy: a training
	# abandoned halfway leaves the model with the weights it already had
	# standardized features, otherwise exp() overflows as soon as the data gets large
	var pending := DTDAScaler.new()
	_fit_work = {
		"m": newX.size(),
		"n": newX[0].size(),
		"W": _array_zeros(newX[0].size()),
		"b": 0.0,
		"X": pending.fit_transform(newX),
		"Y": newY,
		"scaler": pending,
		"round": 0,
	}
	return true

func _model_name() -> String:
	return "DTDALogReg"

## One round of the descent. See [method DTDATools.fit_step].
func fit_step() -> float:
	if _fit_work == null:
		push_error("DTDALogReg: fit_step() called with no training under way")
		return 1.0
	var work: Dictionary = _fit_work
	if int(work["round"]) < iterations:
		_update_weights(work)
		work["round"] = int(work["round"]) + 1
	if int(work["round"]) < iterations:
		return float(work["round"]) / float(iterations)
	m = work["m"]
	n = work["n"]
	W = work["W"]
	b = work["b"]
	X = work["X"]
	Y = work["Y"]
	scaler = work["scaler"]
	_fit_work = null
	return 1.0

## Trains on [param newX], a list of rows of numbers, and [param newY], a 0 or a 1 per row. Answers
## false, and leaves the model as it was, when the data cannot be used.
func fit(newX, newY) -> bool:
	if not fit_begin(newX, newY):
		return false
	return _fit_every_step()

func _sigmoid(newX, newW, newB) -> Array:
	# 1/(1 + e(-(x.dot(w) + b)
	var dotXW = _dot_product(newX, newW)
	var dotXWb = _add_arrays_const(dotXW, newB)
	var dotXWbn = _multiply_array_coef(dotXWb, -1)
	var expXWb = _exp_array_(dotXWbn)
	var expXWb1 = _add_arrays_const(expXWb, 1)
	return _divide_inverse_array_coef(expXWb1, 1)

## The class of each row of [param newX], 0.0 or 1.0.
func predict(newX) -> Array:
	if not _check_fitted("DTDALogReg", W):
		return []
	return predict_proba(newX).map(func(probability): return round(probability))

## The probability that each row of [param newX] belongs to class 1, from 0.0 to 1.0.
func predict_proba(newX) -> Array:
	if not _check_fitted("DTDALogReg", W, "predict_proba()"):
		return []
	return _sigmoid(scaler.transform(newX), W, b)

## The trained model as a dictionary, what [method DTDATools.save] writes.
func to_dict():
	if not _check_fitted("DTDALogReg", W, "save()"):
		return {}
	return {
		"model": "DTDALogReg",
		"version": 1,
		"rate": rate,
		"iterations": iterations,
		"W": W,
		"b": b,
		"scaler": scaler.to_dict(),
	}

## Takes a model written by [method to_dict]. Answers false, and changes nothing, when it cannot be
## used.
func from_dict(data):
	if not _check_model_name(data, "DTDALogReg"):
		return false
	# everything is read aside first and only takes the place of the standing model once the whole
	# file is known to be readable: assigning as it went used to leave a working model with the
	# weights of a file it had just refused
	# absent, malformed and unusable answer the same way: a null is not a list either, and predict()
	# computes with every one of these numbers
	var saved_W = data.get("W")
	if not _check_number_array(saved_W, "DTDALogReg", "weights"):
		return false
	var saved_b = data.get("b", 0)
	if not _check_number(saved_b, "DTDALogReg", "intercept"):
		return false
	var saved_scaler = DTDAScaler.new()
	if not saved_scaler.from_dict(data.get("scaler", {})):
		return false
	rate = data.get("rate", rate)
	iterations = data.get("iterations", iterations)
	W = saved_W
	b = saved_b
	n = W.size()
	scaler = saved_scaler
	return true


# the older underscored spellings, kept working for what already calls them; they only forward

func _fit(newX, newY):
	return fit(newX, newY)

func _predict(newX):
	return predict(newX)
