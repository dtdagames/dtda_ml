class_name DTDATools
## What every model shares: saving, loading, training a slice at a time, and the scores.
##
## Create one on its own to score predictions, for example [code]DTDATools.new().accuracy(y_pred,
## y_test)[/code].

# fit() runs to the end before it returns, which on a forest of 25 trees is several seconds:
# a frozen frame, and a game cannot afford one. The same training can be taken a slice at a
# time instead, one call per frame:
#   if model.fit_begin(X, y):
#       while model.is_fitting():
#           var done: float = model.fit_step()   # one slice, 0.0 to 1.0
# fit() is that loop and nothing more, so every model answers exactly what it always did and
# every assertion that calls fit() exercises the stepping underneath. Nothing is written into
# the model until the last slice: the work in progress lives here, apart, so a training
# abandoned or cancelled halfway leaves the model it was going to replace exactly as it was.
# Either the old one whole or the new one whole, never a half of each: the invariant of a
# refused fit and a refused file, applied to time.
var _fit_work = null

## True between [method fit_begin] and the last [method fit_step].
func is_fitting() -> bool:
	return _fit_work != null

## Abandons the training under way. The model stays the one it was before [method fit_begin].
func fit_cancel() -> void:
	_fit_work = null

# a model that has no stepped training says so rather than looping for ever
## Runs one slice of the training started by [method fit_begin] and answers its progress, from 0.0
## to 1.0. The model only changes on the last slice.
func fit_step() -> float:
	push_error("%s: this model trains in one go, it has no fit_step()" % _model_name())
	_fit_work = null
	return 1.0

## Starts a training to be taken one slice at a time. The base version reports an error and answers
## false: the model trains in one go.
func fit_begin(_newX, _newY) -> bool:
	push_error("%s: this model trains in one go, it has no fit_begin()" % _model_name())
	return false

func _model_name() -> String:
	return "DTDATools"

func _fit_every_step() -> bool:
	while is_fitting():
		fit_step()
	return true

func _check_pair(caller: String, y_pred, y_test) -> bool:
	if y_pred.size() == 0:
		push_error("DTDATools: %s called without any prediction" % caller)
		return false
	if y_pred.size() != y_test.size():
		push_error(
			"DTDATools: %s got %d predictions for %d expected labels" % [
				caller, y_pred.size(), y_test.size()
			]
		)
		return false
	return true

## The percentage of right answers, for the outputs of a given model. [param type] is 0 for a KNN,
## 1 for a linear regression, 2 for a logistic regression, 3 for an SVM.
func get_perf(y_pred, y_test, type: int) -> float:
	if not _check_pair("get_perf()", y_pred, y_test):
		return 0.0

	# a linear regression answers a continuous value, brought back to a label at 0.5
	if type == 1:
		y_pred = _normalize_int(y_pred)
	# an SVM works in -1/1 where the labels are 0/1
	if type == 3:
		y_pred = _normalize_negative(y_pred)
		y_test = _normalize_negative(y_test)
	
	var correctly_classified: int = 0
	var count: int = 0
	for i in y_pred.size() :
		if y_test[i] == y_pred[i]:
			correctly_classified += 1
		count += 1
	
	return snapped(float(correctly_classified) / float(count) *100, 0.01)

## The same list with every value turned into an integer.
func array_to_int(arr) -> Array:
	var tempData = []
	for i in arr:
		tempData.push_back(int(i))
	return tempData

func _normalize_negative(tempData) -> Array:
	var newData = []
	for row in tempData:
		if row == 0:
			row = -1
		newData.push_back(row)
	return newData
func _normalize_int(tempData) -> Array:
	var newData = []
	for row in tempData:
		if row > 0.5:
			row = 1
		else:
			row = 0
		newData.push_back(row)
	return newData
# a value sitting exactly on the boundary goes to 1
func _sign_array(x) -> Array:
	var matrix = []
	for row in x:
		if row>=0:
			row = 1
		else:
			row = -1
		matrix.push_back(row)
	return matrix

## One column of a table, as a list.
func get_variable(tempData, tempColumnId: int) -> Array:
	var newData = []
	for row in tempData:
		newData.push_back(row[tempColumnId])
	return newData

## The same table without one of its columns.
func drop_variable(tempData, tempColumnId: int) -> Array:
	var newData = []
	for i in tempData.size():
		newData.push_back([])
		for u in tempData[i].size():
			if u != tempColumnId:
				newData[i].push_back(tempData[i][u])
	return newData

func _array_zeros(n: int) -> Array:
	var tempW: Array = []
	for i in n:
		tempW.push_back(0)
	return tempW

func _substract_arrays(x1, x2) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(x1[i] - x2[i])
	return matrix
func _sub_arrays_const(x1, b: float) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(x1[i] - b)
	return matrix

func _add_arrays_const(x1, b: float) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(x1[i] + b)
	return matrix

func _multiply_array_coef(x1, b: float) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(x1[i] * b)
	return matrix
# float() so a division between two integers does not discard the decimal part
func _divide_array_coef(x1, b: float) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(x1[i] / float(b))
	return matrix

func _divide_inverse_array_coef(x1, b: float) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(float(b) / x1[i])
	return matrix

func _exp_array_(x1) -> Array:
	var matrix: Array = []
	for i in x1.size():
		matrix.push_back(exp(x1[i]))
	return matrix

func _dot_product(x1, x2) -> Array:
	var matrix: Array = []
	for i in x1.size():
		var res: float = 0.0
		for u in x1[0].size():
			res += x1[i][u] * x2[u]
		matrix.push_back(res)
	return matrix
func _dot_product_simple(x1, x2) -> Array:
	var matrix: Array = []
	var res: float = 0.0
	for i in x1.size():
		res += x1[i] * x2[i]
	matrix.push_back(res)
	return matrix

func _transpose_array(x) -> Array:
	var matrix: Array = []
	for i in x[0].size():
		matrix.push_back([])
		for u in x.size():
			matrix[i].push_back(x[u][i])
	return matrix
func _transpose_simple_array(x) -> Array:
	var matrix: Array = []
	for i in x.size():
		matrix.push_back(x[i])
	return matrix

func _sum_array(x) -> float:
	var total: float = 0.0
	for i in x.size():
		total += x[i]
	return total

func _mean_array(x) -> float:
	if x.size() == 0:
		return 0.0
	return float(_sum_array(x)) / float(x.size())

# standard deviation, 1.0 when the column is constant so it stays safe to divide by
func _std_array(x) -> float:
	if x.size() == 0:
		return 1.0
	var mean: float = _mean_array(x)
	var total: float = 0.0
	for i in x.size():
		total += (x[i] - mean)**2
	var deviation: float = sqrt(total / float(x.size()))
	if deviation == 0.0:
		return 1.0
	return deviation

# report a clear error instead of crashing deep in the math
func _check_fitted(model_name: String, trained_value, called: String = "predict()") -> bool:
	if trained_value == null:
		push_error("%s: %s called before fit()" % [model_name, called])
		return false
	return true

# wrap a 1D array into a single column matrix, so DTDAScaler can handle a target
func _column_to_matrix(x) -> Array:
	var matrix: Array = []
	for i in x.size():
		matrix.push_back([x[i]])
	return matrix

func _matrix_to_column(x) -> Array:
	var column: Array = []
	for i in x.size():
		column.push_back(x[i][0])
	return column

## The percentage of predictions equal to the expected label, from 0 to 100.
func accuracy(y_pred, y_test) -> float:
	if not _check_pair("accuracy()", y_pred, y_test):
		return 0.0
	var correct: int = 0
	for i in y_pred.size():
		if y_pred[i] == y_test[i]:
			correct += 1
	return snapped(float(correct) / float(y_pred.size()) * 100, 0.01)

## How many predictions are true and false positives and negatives, under the keys tp, fp, tn and
## fn. [param positive] is the label that counts as positive.
func confusion_matrix(y_pred, y_test, positive = 1) -> Dictionary:
	if not _check_pair("confusion_matrix()", y_pred, y_test):
		return {}
	var counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
	for i in y_pred.size():
		var predicted_positive = y_pred[i] == positive
		var actually_positive = y_test[i] == positive
		if predicted_positive and actually_positive:
			counts["tp"] += 1
		elif predicted_positive:
			counts["fp"] += 1
		elif actually_positive:
			counts["fn"] += 1
		else:
			counts["tn"] += 1
	return counts

## Among the rows predicted positive, the share that really is, from 0 to 1.
func precision(y_pred, y_test, positive = 1) -> float:
	var counts = confusion_matrix(y_pred, y_test, positive)
	if counts.is_empty():
		return 0.0
	var predicted = counts["tp"] + counts["fp"]
	# nothing was predicted positive, so nothing was predicted wrong either
	if predicted == 0:
		return 0.0
	return snapped(float(counts["tp"]) / float(predicted), 0.0001)

## Among the rows really positive, the share that was found, from 0 to 1.
func recall(y_pred, y_test, positive = 1) -> float:
	var counts = confusion_matrix(y_pred, y_test, positive)
	if counts.is_empty():
		return 0.0
	var actual = counts["tp"] + counts["fn"]
	if actual == 0:
		return 0.0
	return snapped(float(counts["tp"]) / float(actual), 0.0001)

## The balance between [method precision] and [method recall], from 0 to 1.
func f1_score(y_pred, y_test, positive = 1) -> float:
	var p = precision(y_pred, y_test, positive)
	var r = recall(y_pred, y_test, positive)
	if p + r == 0:
		return 0.0
	return snapped(2 * p * r / (p + r), 0.0001)

## The mean of the squared errors.
func mse(y_pred, y_test) -> float:
	if not _check_pair("mse()", y_pred, y_test):
		return 0.0
	var total: float = 0.0
	for i in y_pred.size():
		total += (y_test[i] - y_pred[i])**2
	return total / float(y_pred.size())

## The root of [method mse], in the unit of the target.
func rmse(y_pred, y_test) -> float:
	return sqrt(mse(y_pred, y_test))

## The mean of the absolute errors, less sensitive to outliers than [method rmse].
func mae(y_pred, y_test) -> float:
	if not _check_pair("mae()", y_pred, y_test):
		return 0.0
	var total: float = 0.0
	for i in y_pred.size():
		total += abs(y_test[i] - y_pred[i])
	return total / float(y_pred.size())

## The share of the variance explained: 1.0 is a perfect fit, and below 0 is worse than always
## answering the mean.
func r2_score(y_pred, y_test) -> float:
	if not _check_pair("r2_score()", y_pred, y_test):
		return 0.0
	var mean: float = _mean_array(y_test)
	var residual: float = 0.0
	var total: float = 0.0
	for i in y_test.size():
		residual += (y_test[i] - y_pred[i])**2
		total += (y_test[i] - mean)**2
	# every expected value is the same, the variance to explain is null
	if total == 0.0:
		return 0.0
	return snapped(1.0 - residual / total, 0.0001)

## The trained model as a dictionary, what [method save] writes.
func to_dict() -> Dictionary:
	push_error("DTDATools: this class cannot be saved")
	return {}

## Takes a model written by [method to_dict]. Answers false, and changes nothing, when it cannot be
## used.
func from_dict(_data) -> bool:
	push_error("DTDATools: this class cannot be loaded")
	return false

# a number read out of a file has to be one: a file lives in user://, where it can be edited by
# hand, and a text where a number belongs would load and only fall apart at the first prediction
func _check_number(value, model_name: String, field: String) -> bool:
	if not (typeof(value) in [TYPE_INT, TYPE_FLOAT]):
		push_error("%s: the saved %s is not a number" % [model_name, field])
		return false
	# a nan and an inf carry a numeric type and are not numbers anything can compute with: a nan
	# answers false to every comparison and spreads through every weight it touches without a word
	if typeof(value) == TYPE_FLOAT and not is_finite(value):
		push_error(
			"%s: the saved %s is %s, which is not a number to compute with" % [model_name, field, value]
		)
		return false
	return true

# the same for a list of numbers, which also has to hold something
func _check_number_array(values, model_name: String, field: String) -> bool:
	if typeof(values) != TYPE_ARRAY:
		push_error("%s: the saved %s is not a list" % [model_name, field])
		return false
	if values.size() == 0:
		push_error("%s: the saved %s is empty" % [model_name, field])
		return false
	for value in values:
		if not (typeof(value) in [TYPE_INT, TYPE_FLOAT]):
			push_error("%s: the saved %s holds something that is not a number" % [model_name, field])
			return false
		if typeof(value) == TYPE_FLOAT and not is_finite(value):
			push_error(
				"%s: the saved %s holds %s, which is not a number to compute with" % [model_name, field, value]
			)
			return false
	return true

# what fit() is handed comes from the caller rather than from a file, where one unlucky division
# upstream is enough: the rows are weighed before anything is written down, so a working model is
# never left holding a nan or half rewritten by a fit that raised in the middle
func _check_matrix(X, model_name: String) -> bool:
	if typeof(X) != TYPE_ARRAY or X.size() == 0:
		push_error("%s: fit() got no rows to learn from" % model_name)
		return false
	var width: int = 0
	for i in X.size():
		if not _check_number_array(X[i], model_name, "row %d" % i):
			return false
		if i == 0:
			width = X[i].size()
		elif X[i].size() != width:
			push_error(
				"%s: fit() got a row of %d columns next to a row of %d" % [model_name, X[i].size(), width]
			)
			return false
	return true

# as many labels as there are rows. What the labels hold is left alone: a KNN answers them back as
# they came and a classifier only counts them, so a label can be a string, and often is
func _check_labels(X, y, model_name: String) -> bool:
	if typeof(y) != TYPE_ARRAY:
		push_error("%s: fit() got labels that are not a list" % model_name)
		return false
	if y.size() != X.size():
		push_error("%s: fit() got %d rows and %d labels" % [model_name, X.size(), y.size()])
		return false
	return true

# guard against loading a KNN file into a linear regression
func _check_model_name(data, expected: String) -> bool:
	var found = data.get("model", "unknown")
	if found != expected:
		push_error("%s: this file holds a '%s' model" % [expected, found])
		return false
	return true

# No self. on the calls to this one, and that is not an oversight: there is no global save()
# for a bare save(path) to reach, so it finds this method. Its neighbour load() has a global
# of the same name, which wins, and every call to it is qualified for that reason alone.
## Writes the trained model to a JSON file and answers true on success. Use a user:// path: res://
## is read only once the game is exported.
func save(path: String) -> bool:
	var data = to_dict()
	if data.is_empty():
		return false
	var file = FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		push_error("DTDATools: cannot write %s (%s)" % [path, error_string(FileAccess.get_open_error())])
		return false
	# full precision, otherwise the weights are truncated on the way out
	file.store_string(JSON.stringify(data, "\t", true, true))
	file.close()
	return true

## Reads a model written by [method save]. Answers false, and changes nothing, when the file cannot
## be used.
func load(path: String) -> bool:
	if not FileAccess.file_exists(path):
		push_error("DTDATools: %s does not exist" % path)
		return false
	var file = FileAccess.open(path, FileAccess.READ)
	if file == null:
		push_error("DTDATools: cannot read %s (%s)" % [path, error_string(FileAccess.get_open_error())])
		return false
	var data = JSON.parse_string(file.get_as_text())
	file.close()
	if typeof(data) != TYPE_DICTIONARY:
		push_error("DTDATools: %s is not a valid model file" % path)
		return false
	return from_dict(data)

# the older underscored spellings, kept working for what already calls them; they only forward

func _get_perf(y_pred, y_test, type):
	return get_perf(y_pred, y_test, type)

func _getVariable(tempData, tempColumnId):
	return get_variable(tempData, tempColumnId)

func _dropVariable(tempData, tempColumnId):
	return drop_variable(tempData, tempColumnId)

func _accuracy(y_pred, y_test):
	return accuracy(y_pred, y_test)

func _confusion_matrix(y_pred, y_test, positive = 1):
	return confusion_matrix(y_pred, y_test, positive)

func _precision(y_pred, y_test, positive = 1):
	return precision(y_pred, y_test, positive)

func _recall(y_pred, y_test, positive = 1):
	return recall(y_pred, y_test, positive)

func _f1_score(y_pred, y_test, positive = 1):
	return f1_score(y_pred, y_test, positive)

func _mse(y_pred, y_test):
	return mse(y_pred, y_test)

func _rmse(y_pred, y_test):
	return rmse(y_pred, y_test)

func _mae(y_pred, y_test):
	return mae(y_pred, y_test)

func _r2_score(y_pred, y_test):
	return r2_score(y_pred, y_test)

func _to_dict():
	return to_dict()

func _from_dict(_data):
	return from_dict(_data)

func _save(path):
	return save(path)

# self. is not decoration here: a bare load() is the engine global that reads a resource and wins
# over a method of the same name; from outside, model.load(path) reaches this one
func _load(path):
	return self.load(path)
