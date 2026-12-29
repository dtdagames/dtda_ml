extends DTDATools

class_name DTDATree
## Predicts by asking one question after another, each comparing a column to a threshold.
##
## It classifies or regresses, needs no scaling, and separates what a straight line cannot. A deep
## tree learns its training set by heart: see [DTDAForest].

# CLASSIFIER splits on the Gini impurity and a leaf answers the majority label, REGRESSOR splits on
# the variance and a leaf answers the mean
## With CLASSIFIER a leaf answers its majority label, with REGRESSOR the mean of its rows.
enum { CLASSIFIER, REGRESSOR }

# max_features is what DTDAForest needs from a tree: how many features a single split may look at,
# drawn again at every node.
# 0, the default, means all of them in order and draws nothing, so a lone tree behaves as it always
# did; a forest whose trees each looked at every feature would grow the same tree over and over, and
# averaging identical trees gains nothing

var m: int = 0
var n: int = 0
var mode: int
var max_depth: int
var min_samples_split: int
var max_features: int
var rng: RandomNumberGenerator
var X
var Y
# the label of each training row as an index, so a sweep counts in plain integers
var _codes: Array = []
var _code_count: int = 0
## The tree itself, nested dictionaries: a branch holds feature, threshold, left and right, a leaf
## holds its answer under leaf.
var root

## [param tree_max_depth] limits how many questions follow each other. A node of fewer rows than
## [param tree_min_samples_split] is not cut. [param tree_mode] is CLASSIFIER or REGRESSOR. [param
## tree_max_features] is how many columns, drawn at random, a cut may look at, 0 meaning all of
## them.
func _init(
	tree_max_depth: int = 5,
	tree_min_samples_split: int = 2,
	tree_mode: int = CLASSIFIER,
	tree_max_features: int = 0
) -> void:
	max_depth = tree_max_depth
	min_samples_split = tree_min_samples_split
	mode = tree_mode
	max_features = tree_max_features
	rng = RandomNumberGenerator.new()

## Fixes the draw of the columns. Of no use while max_features is 0, where nothing is drawn.
func set_seed(value: int) -> void:
	rng.seed = value

# Gini impurity of the labels held by the given rows, 0.0 when they all agree
func _gini(rows) -> float:
	var counts = {}
	for i in rows:
		counts[Y[i]] = counts.get(Y[i], 0) + 1
	var impurity: float = 1.0
	for label in counts:
		var p = float(counts[label]) / float(rows.size())
		impurity -= p * p
	return impurity

func _variance(rows) -> float:
	var values = []
	for i in rows:
		values.push_back(Y[i])
	var mean = _mean_array(values)
	var total = 0.0
	for value in values:
		total += (value - mean)**2
	return total / float(values.size())

func _impurity(rows) -> float:
	if rows.size() == 0:
		return 0.0
	if mode == REGRESSOR:
		return _variance(rows)
	return _gini(rows)

func _features_for_split() -> Array:
	var every: Array = []
	for feature in n:
		every.push_back(feature)
	# the default path draws nothing, so it stays identical run after run
	if max_features <= 0 or max_features >= n:
		return every
	# without replacement, so no feature is weighed twice in the same split
	var drawn: Array = []
	for i in max_features:
		drawn.push_back(every.pop_at(rng.randi() % every.size()))
	return drawn

# halfway between two neighbours, never under the lower one nor on the upper one, or a side would be
# left empty: the middle of two floats that touch can round up, the sum of two huge ones overflow
func _threshold_between(low, high):
	var middle = (low + high) / 2.0
	return middle if low <= middle and middle < high else low

# two cuts of equal worth rarely come out equal to the last digit, and rounding would then pick the
# column: under a millionth of a millionth it is a tie, and the first one met keeps it
func _beats(score: float, best: float) -> bool:
	return score > best + abs(best) * 1e-12

# Both sweeps walk a column sorted once, moving one row at a time to the left side, and score every
# cut from running totals instead of weighing both sides afresh. They answer [score, position] and
# the higher score is the lower weighted impurity: what they leave out is the same for every cut of
# the node.
# Gini: the squares of the counts, over the size of the side
func _best_class_cut(column) -> Array:
	var total: int = column.size()
	var left: Array = _array_zeros(_code_count)
	var right: Array = _array_zeros(_code_count)
	for pair in column:
		right[_codes[pair[1]]] += 1
	var left_squares: int = 0
	var right_squares: int = 0
	for count in right:
		right_squares += count * count
	var best: Array = [-1.0, 0]
	for i in range(1, total):
		var code: int = _codes[column[i - 1][1]]
		left_squares += 2 * left[code] + 1
		right_squares -= 2 * right[code] - 1
		left[code] += 1
		right[code] -= 1
		if column[i][0] == column[i - 1][0]:
			continue
		var score: float = left_squares / float(i) + right_squares / float(total - i)
		if _beats(score, best[0]):
			best = [score, i]
	return best

# Variance: the square of the sum, over the size of the side. The labels are taken from their mean
# first, which makes the two sums opposite and keeps large targets from drowning the difference
func _best_value_cut(column) -> Array:
	var total: int = column.size()
	var mean: float = 0.0
	for pair in column:
		mean += Y[pair[1]] / float(total)
	var left_sum: float = 0.0
	var best: Array = [-1.0, 0]
	for i in range(1, total):
		left_sum += Y[column[i - 1][1]] - mean
		if column[i][0] == column[i - 1][0]:
			continue
		var score: float = left_sum * left_sum * (1.0 / i + 1.0 / (total - i))
		if _beats(score, best[0]):
			best = [score, i]
	return best

# the split lowering the impurity the most, or an empty dictionary when none does: when max_features
# hides every usable feature from a node, that node becomes a leaf, which only happens in a forest
func _best_split(rows) -> Dictionary:
	# a split of gain 0 is still worth taking: on a XOR no single feature helps at the root, yet each
	# half becomes separable one level down. No score is negative, so only the absence of any usable
	# threshold leaves this empty
	var best_score: float = -1.0
	var best_feature: int = -1
	var threshold
	for feature in _features_for_split():
		var column: Array = []
		for i in rows:
			# float() is load bearing: two pairs compare the type of their values before the values, so in
			# a mixed column every integer would come out ahead of every float
			column.push_back([float(X[i][feature]), i])
		column.sort()
		var cut: Array = _best_value_cut(column) if mode == REGRESSOR else _best_class_cut(column)
		if _beats(cut[0], best_score):
			best_score = cut[0]
			best_feature = feature
			threshold = _threshold_between(column[cut[1] - 1][0], column[cut[1]][0])
	if best_feature == -1:
		return {}
	# the rows keep their order on both sides, which is what settles a tie between labels in a leaf
	var left: Array = []
	var right: Array = []
	for i in rows:
		if X[i][best_feature] <= threshold:
			left.push_back(i)
		else:
			right.push_back(i)
	return {"feature": best_feature, "threshold": threshold, "left": left, "right": right}

func _leaf_value(rows):
	var values = []
	for i in rows:
		values.push_back(Y[i])
	if mode == REGRESSOR:
		return _mean_array(values)
	var counts = {}
	for value in values:
		counts[value] = counts.get(value, 0) + 1
	var leaf = values[0]
	var best_count = 0
	for value in values:
		if counts[value] > best_count:
			leaf = value
			best_count = counts[value]
	return leaf

func _build(rows, depth):
	if depth >= max_depth or rows.size() < min_samples_split or _impurity(rows) == 0.0:
		return {"leaf": _leaf_value(rows)}
	var split = _best_split(rows)
	# no split lowers the impurity, for instance when identical rows carry different labels
	if split.is_empty():
		return {"leaf": _leaf_value(rows)}
	return {
		"feature": split["feature"],
		"threshold": split["threshold"],
		"left": _build(split["left"], depth + 1),
		"right": _build(split["right"], depth + 1),
	}

## Trains on [param newX], a list of rows of numbers, and [param newY], one label per row. Answers
## false, and leaves the model as it was, when the data cannot be used. A label can be of any type
## when classifying.
func fit(newX, newY) -> bool:
	# the rows are weighed before a single field is written: a fit that took them as they came would
	# leave a working model holding a nan, or half rewritten by a raise in the middle
	if not _check_matrix(newX, "DTDATree"):
		return false
	if not _check_labels(newX, newY, "DTDATree"):
		return false
	# a leaf answers the mean when regressing, so the labels are numbers there; when classifying it
	# only counts them, and a label can be whatever names a class
	if mode == REGRESSOR and not _check_number_array(newY, "DTDATree", "labels"):
		return false
	m = newX.size()
	n = newX[0].size()
	X = newX
	Y = newY

	var rows = []
	var known = {}
	_codes = []
	for i in m:
		rows.push_back(i)
		if not known.has(Y[i]):
			known[Y[i]] = known.size()
		_codes.push_back(known[Y[i]])
	_code_count = known.size()
	root = _build(rows, 0)
	return true

func _predict_row(row):
	var node = root
	while not node.has("leaf"):
		# int() because a tree read back from JSON carries its feature index as a float
		if row[int(node["feature"])] <= node["threshold"]:
			node = node["left"]
		else:
			node = node["right"]
	return node["leaf"]

## One label per row of [param newX], or one number when regressing.
func predict(newX) -> Array:
	if not _check_fitted("DTDATree", root):
		return []
	var pred = []
	for i in newX.size():
		pred.push_back(_predict_row(newX[i]))
	return pred

## The trained model as a dictionary, what [method DTDATools.save] writes.
func to_dict() -> Dictionary:
	if not _check_fitted("DTDATree", root, "save()"):
		return {}
	return {
		"model": "DTDATree",
		"version": 1,
		"mode": mode,
		"max_depth": max_depth,
		"min_samples_split": min_samples_split,
		"max_features": max_features,
		"root": root,
	}

# every node a prediction can walk through, checked with a list rather than a recursion. What cannot
# be checked is a feature the rows will not have: the file does not say how wide they were
func _check_nodes(saved_root, saved_mode: int) -> bool:
	var pending: Array = [saved_root]
	while not pending.is_empty():
		var node = pending.pop_back()
		if typeof(node) != TYPE_DICTIONARY:
			push_error("DTDATree: the saved tree holds something that is not a node")
			return false
		if node.has("leaf"):
			# a classifier answers its label as it came, a regressor computes with it
			if saved_mode == REGRESSOR and not _check_number(node["leaf"], "DTDATree", "leaf"):
				return false
			continue
		var feature = node.get("feature")
		if not _check_number(feature, "DTDATree", "feature"):
			return false
		if feature < 0 or feature != int(feature):
			push_error("DTDATree: the saved tree splits on a feature numbered %s" % feature)
			return false
		if not _check_number(node.get("threshold"), "DTDATree", "threshold"):
			return false
		pending.push_back(node.get("left"))
		pending.push_back(node.get("right"))
	return true

## Takes a model written by [method to_dict]. Answers false, and changes nothing, when it cannot be
## used.
func from_dict(data) -> bool:
	if not _check_model_name(data, "DTDATree"):
		return false
	# a model file lives in user://, where it can be edited by hand, and DTDAForest hands whole
	# subtrees straight to this function. Nothing is written into the tree until the file has been
	# read: a refused file leaves a working tree as it was, growth limits included
	var saved_mode = data.get("mode", CLASSIFIER)
	if not _check_number(saved_mode, "DTDATree", "mode"):
		return false
	if saved_mode != CLASSIFIER and saved_mode != REGRESSOR:
		push_error("DTDATree: the saved mode is neither of the two modes, %s" % saved_mode)
		return false
	# max_features is absent from the files written before the forest existed, and 0 is what they did
	var limits: Array = [
		data.get("max_depth", max_depth),
		data.get("min_samples_split", min_samples_split),
		data.get("max_features", 0),
	]
	for limit in limits:
		if not _check_number(limit, "DTDATree", "growth limit"):
			return false
	var saved_root = data.get("root")
	# absent and malformed answer the same way: a null is not a node either
	if not _check_nodes(saved_root, int(saved_mode)):
		return false
	mode = int(saved_mode)
	max_depth = int(limits[0])
	min_samples_split = int(limits[1])
	max_features = int(limits[2])
	root = saved_root
	return true


# the older underscored spellings, kept working for what already calls them; they only forward

func _set_seed(value):
	set_seed(value)

func _fit(newX, newY):
	return fit(newX, newY)

func _predict(newX):
	return predict(newX)

