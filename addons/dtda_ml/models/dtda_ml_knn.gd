extends DTDATools

class_name DTDAKNN
## Answers the most frequent label among the closest training rows.
##
## Nothing is computed while training, everything while predicting, so it suits small training
## sets. The distance mixes every column: scale them with a [DTDAScaler] when their units differ.

var X
var Y
var num_neighbors: int

## [param neighbors] is how many of the closest rows vote.
func _init(neighbors: int = 3) -> void:
	num_neighbors = neighbors

func _euclidean_distance(row1, row2) -> float:
	var distance: float = 0.0
	for i in row1.size():
		distance += (row1[i] - row2[i])**2
	return sqrt(distance)

func _get_neighbors(test_row) -> Array:
	var distances: Array = []
	var i: int = 0
	for train_row in X:
		var dist = _euclidean_distance(test_row, train_row)
		distances.push_back([i, dist])
		i += 1
	distances.sort_custom(func(a, b): return a[1] < b[1])
	var neighbors: Array = []
	var tempNeighbors: int = num_neighbors
	if num_neighbors > X.size():
		tempNeighbors = X.size()
	for u in tempNeighbors:
		neighbors.push_back(distances[u][0])
	return neighbors

## Keeps [param newX], a list of rows of numbers, and [param newY], one label per row, of any type.
## Answers false, and leaves the model as it was, when the data cannot be used.
func fit(newX, newY) -> bool:
	# the rows are weighed before a single field is written: a fit that took them as they came would
	# leave a working model holding a nan, or half rewritten by a raise in the middle
	if not _check_matrix(newX, "DTDAKNN"):
		return false
	if not _check_labels(newX, newY, "DTDAKNN"):
		return false
	X = newX
	Y = newY
	return true

# most frequent label among the neighbors, ties go to the closest one
func _majority_vote(output_values):
	var counts: Dictionary = {}
	for value in output_values:
		counts[value] = counts.get(value, 0) + 1
	var tempPred = output_values[0]
	var best_count: int = 0
	# output_values is ordered from the closest to the farthest neighbor, so a strict comparison keeps
	# the closest label on equality
	for value in output_values:
		if counts[value] > best_count:
			tempPred = value
			best_count = counts[value]
	return tempPred

## One label per row of [param newX]. On a tie, the closest neighbour wins.
func predict(newX) -> Array:
	if not _check_fitted("DTDAKNN", X):
		return []
	var pred: Array = []
	for i in newX.size():
		var neighbors = _get_neighbors(newX[i])
		var output_values = []
		for rowId in neighbors:
			output_values.push_back(Y[rowId])
		pred.push_back(_majority_vote(output_values))
	return pred

## The trained model as a dictionary, what [method DTDATools.save] writes.
func to_dict():
	if not _check_fitted("DTDAKNN", X, "save()"):
		return {}
	return {
		"model": "DTDAKNN",
		"version": 1,
		"num_neighbors": num_neighbors,
		"X": X,
		"Y": Y,
	}

## Takes a model written by [method to_dict]. Answers false, and changes nothing, when it cannot be
## used.
func from_dict(data):
	if not _check_model_name(data, "DTDAKNN"):
		return false
	# everything is read aside first and only takes the place of the standing model once the whole
	# file is known to be readable: a file lives in user://, where it can be edited by hand, and a
	# training set that is a text used to load with a success and fall apart at the first prediction
	# _get_neighbors() counts k out at every prediction, so it belongs with X and Y and not with the
	# settings fit() reads: a text answered null, and a count of zero or less a list of nulls, both
	# after loading with a success
	var saved_k = data.get("num_neighbors", num_neighbors)
	if not _check_number(saved_k, "DTDAKNN", "neighbour count"):
		return false
	if saved_k < 1:
		push_error("DTDAKNN: the saved neighbour count is %s, it takes at least one" % saved_k)
		return false
	var saved_X = data.get("X")
	var saved_Y = data.get("Y")
	if typeof(saved_X) != TYPE_ARRAY or typeof(saved_Y) != TYPE_ARRAY:
		push_error("DTDAKNN: the saved model has no training set")
		return false
	if saved_X.size() == 0 or saved_X.size() != saved_Y.size():
		push_error(
			"DTDAKNN: the saved model holds %d rows and %d labels" % [saved_X.size(), saved_Y.size()]
		)
		return false
		# _euclidean_distance() subtracts one row from another, column by column; the labels are left
		# alone, a KNN answers them as they come and they can be anything
	for row in saved_X:
		if not _check_number_array(row, "DTDAKNN", "training row"):
			return false
	num_neighbors = saved_k
	X = saved_X
	Y = saved_Y
	return true


# the older underscored spellings, kept working for what already calls them; they only forward

func _fit(newX, newY):
	return fit(newX, newY)

func _predict(newX):
	return predict(newX)
