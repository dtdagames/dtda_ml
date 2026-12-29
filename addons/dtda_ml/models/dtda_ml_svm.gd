extends DTDATools

class_name DTDASVM
## Tells two classes apart by the widest margin between them.
##
## Trained on labels 0 or -1 and 1, it answers -1 or 1. The columns are scaled inside.

var m: int = 0
var n: int = 0
var lr: float
var lambda: float
var iter: int
var W
var b
var scaler

## [param learning_rate] is the size of a step of the descent, [param lambda_param] how much a wide
## margin matters against a misplaced row, [param n_iters] how many passes are made over the rows.
func _init(learning_rate: float = 0.01, lambda_param: float = 0.01, n_iters: int = 1000) -> void:
	lr = learning_rate
	lambda = lambda_param
	iter = n_iters

## Starts the same training as [method fit], to be taken one slice at a time with [method
## DTDATools.fit_step]. Answers false when the data cannot be used.
func fit_begin(newX, newY) -> bool:
	# the rows are weighed before a single field is written: a fit that took them as they came would
	# leave a working model holding a nan, or half rewritten by a raise in the middle
	if not _check_matrix(newX, "DTDASVM"):
		return false
	if not _check_labels(newX, newY, "DTDASVM"):
		return false
	# the descent multiplies by the label, so it has to be a number
	if not _check_number_array(newY, "DTDASVM", "labels"):
		return false
	# the slice is one pass over the rows, and the passes run on their own copy: a training abandoned
	# halfway leaves the model with the weights it already had
	# standardized features, the descent is unstable otherwise
	var pending := DTDAScaler.new()
	var start_W: Array = []
	for i in newX[0].size():
		start_W.push_back(0)
	_fit_work = {
		"m": newX.size(),
		"n": newX[0].size(),
		"W": start_W,
		"b": 0.0,
		"X": pending.fit_transform(newX),
		"y2": _normalize_negative(newY),
		"scaler": pending,
		"round": 0,
	}
	return true

func _model_name() -> String:
	return "DTDASVM"

## One pass over the rows. See [method DTDATools.fit_step].
func fit_step() -> float:
	if _fit_work == null:
		push_error("DTDASVM: fit_step() called with no training under way")
		return 1.0
	var work: Dictionary = _fit_work
	if int(work["round"]) < iter:
		_one_pass(work)
		work["round"] = int(work["round"]) + 1
	if int(work["round"]) < iter:
		return float(work["round"]) / float(iter)
	m = work["m"]
	n = work["n"]
	W = work["W"]
	b = work["b"]
	scaler = work["scaler"]
	_fit_work = null
	return 1.0

## Trains on [param newX], a list of rows of numbers, and [param newY], one label per row. Answers
## false, and leaves the model as it was, when the data cannot be used.
func fit(newX, newY) -> bool:
	if not fit_begin(newX, newY):
		return false
	return _fit_every_step()

func _one_pass(work: Dictionary) -> void:
	var X = work["X"]
	var y2 = work["y2"]
	var W = work["W"]
	var b = work["b"]
	for i in X.size():
		var dotXW: Array = _dot_product_simple(X[i], W)
		var dotXWb: Array = _sub_arrays_const(dotXW, b)
		var ti: Array = _multiply_array_coef(dotXWb, y2[i])
		
		if ti[0] >= 1:
			var coefLW: Array = _multiply_array_coef(W, 2.0 * lambda)
			var coefLR: Array = _multiply_array_coef(coefLW, lr)
			W = _substract_arrays(W, coefLR)
		else:
			var coefXY: Array = _multiply_array_coef(X[i], y2[i])
			var coefLW: Array = _multiply_array_coef(W, 2.0 * lambda)
			var subLWXY: Array = _substract_arrays(coefLW, coefXY)
			var coefLR: Array = _multiply_array_coef(subLWXY, lr)
			W = _substract_arrays(W, coefLR)
			b = b - (lr*y2[i])
	work["W"] = W
	work["b"] = b

## The class of each row of [param newX], -1 or 1.
func predict(newX) -> Array:
	if not _check_fitted("DTDASVM", W):
		return []
	var dotXW = _dot_product(scaler.transform(newX), W)
	var predY = _sub_arrays_const(dotXW, b)
	return _sign_array(predY)

## The trained model as a dictionary, what [method DTDATools.save] writes.
func to_dict():
	if not _check_fitted("DTDASVM", W, "save()"):
		return {}
	return {
		"model": "DTDASVM",
		"version": 1,
		"lr": lr,
		"lambda": lambda,
		"iter": iter,
		"W": W,
		"b": b,
		"scaler": scaler.to_dict(),
	}

## Takes a model written by [method to_dict]. Answers false, and changes nothing, when it cannot be
## used.
func from_dict(data):
	if not _check_model_name(data, "DTDASVM"):
		return false
	# everything is read aside first and only takes the place of the standing model once the whole
	# file is known to be readable: assigning as it went used to leave a working model with the
	# weights of a file it had just refused
	# absent, malformed and unusable answer the same way: a null is not a list either, and predict()
	# computes with every one of these numbers
	var saved_W = data.get("W")
	if not _check_number_array(saved_W, "DTDASVM", "weights"):
		return false
	var saved_b = data.get("b", 0)
	if not _check_number(saved_b, "DTDASVM", "intercept"):
		return false
	var saved_scaler = DTDAScaler.new()
	if not saved_scaler.from_dict(data.get("scaler", {})):
		return false
	lr = data.get("lr", lr)
	lambda = data.get("lambda", lambda)
	iter = data.get("iter", iter)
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
