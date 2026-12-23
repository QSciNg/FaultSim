////////////////////////////////////////////////////////////
/// @file Mod2.cpp
/// @brief Implementation of dense GF(2) linear algebra ported from @c ldpc.mod2.
///
/// Row reduction follows @c ldpc/mod2/_legacy_v1.py; the kernel, pivot rows, row span, row complement and
/// distance routines follow @c ldpc/src_cpp/gf2dense.hpp and @c gf2sparse_linalg.hpp.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Mod2.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Converts an Eigen index to std::size_t; Eigen sizes are never negative.
///
/// @param index Eigen row or column count or index.
/// @return The same value as std::size_t.
////////////////////////////////////////////////////////////
static std::size_t ToSize(const Eigen::Index index) {
  return static_cast<std::size_t>(index);
}

////////////////////////////////////////////////////////////
/// @brief Converts a std::size_t to an Eigen index.
///
/// @param value Count or index that fits a matrix dimension.
/// @return The same value as Eigen::Index.
////////////////////////////////////////////////////////////
static Eigen::Index ToIndex(const std::size_t value) {
  return static_cast<Eigen::Index>(value);
}

////////////////////////////////////////////////////////////
/// @brief Throws unless every entry of @p vector is zero or one.
///
/// @param vector Vector to check.
/// @param context Caller name used in the error message.
/// @throws std::invalid_argument If an entry is neither zero nor one.
////////////////////////////////////////////////////////////
static void RequireBinaryVector(const Mod2Vector& vector, const std::string& context) {
  if ((vector.array() > 1).any()) {
    throw std::invalid_argument(context + ": vector entries must be 0 or 1");
  }
}

////////////////////////////////////////////////////////////
/// @brief Swaps two rows in place.
///
/// @param matrix Matrix updated in place.
/// @param first First row.
/// @param second Second row.
////////////////////////////////////////////////////////////
static void SwapRows(Mod2Matrix& matrix, const Eigen::Index first, const Eigen::Index second) {
  if (first != second) {
    matrix.row(first).swap(matrix.row(second));
  }
}

////////////////////////////////////////////////////////////
/// @brief Hamming weight of a binary row or vector.
///
/// @param vector Binary vector.
/// @return Number of ones.
////////////////////////////////////////////////////////////
static int Weight(const Mod2Vector& vector) {
  return static_cast<int>(vector.cast<int>().sum());
}

////////////////////////////////////////////////////////////
/// @brief Keeps the lowest-weight distinct codewords seen so far.
////////////////////////////////////////////////////////////
class LowWeightWords {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Creates an empty store.
    ///
    /// @param capacity Number of words to keep.
    ////////////////////////////////////////////////////////////
    explicit LowWeightWords(const std::size_t capacity) : capacity(capacity) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Offers a nonzero codeword; keeps it if it is new and among the lightest.
    ///
    /// @param word Codeword.
    /// @param weight Its Hamming weight.
    ////////////////////////////////////////////////////////////
    void Offer(const Mod2Vector& word, const int weight) {
      if (capacity == 0 || (words.size() == capacity && weight >= words.back().first)) {
        return;
      }
      for (const auto& [keptWeight, kept] : words) {
        if (keptWeight == weight && kept == word) {
          return;
        }
      }
      const auto position = std::upper_bound(
          words.begin(), words.end(), weight, [](const int value, const auto& entry) { return value < entry.first; });
      words.insert(position, {weight, word});
      if (words.size() > capacity) {
        words.pop_back();
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Returns the kept words, one per row, in increasing weight.
    ///
    /// @param columns Codeword length, used when no word was kept.
    /// @return Matrix of kept words.
    ////////////////////////////////////////////////////////////
    Mod2Matrix ToMatrix(const Eigen::Index columns) const {
      Mod2Matrix result(ToIndex(words.size()), columns);
      for (std::size_t index = 0; index < words.size(); ++index) {
        result.row(ToIndex(index)) = words[index].second.transpose();
      }
      return result;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Number of words to keep.
    ////////////////////////////////////////////////////////////
    std::size_t capacity = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Kept words with their weights, in increasing weight.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<int, Mod2Vector>> words;
};

void Mod2RequireBinary(const Mod2Matrix& matrix, const std::string& context) {
  if ((matrix.array() > 1).any()) {
    throw std::invalid_argument(context + ": matrix entries must be 0 or 1");
  }
}

Mod2Matrix Mod2Identity(const std::size_t size) {
  return Mod2Matrix::Identity(ToIndex(size), ToIndex(size));
}

Mod2Matrix Mod2Multiply(const Mod2Matrix& left, const Mod2Matrix& right) {
  if (left.cols() != right.rows()) {
    throw std::invalid_argument("Mod2Multiply: inner dimensions differ");
  }
  const Eigen::MatrixXi product = left.cast<int>() * right.cast<int>();
  return product.unaryExpr([](const int value) { return static_cast<std::uint8_t>(value & 1); });
}

Mod2Vector Mod2MultiplyVector(const Mod2Matrix& matrix, const Mod2Vector& vector) {
  if (matrix.cols() != vector.rows()) {
    throw std::invalid_argument("Mod2MultiplyVector: matrix columns and vector length differ");
  }
  const Eigen::VectorXi product = matrix.cast<int>() * vector.cast<int>();
  return product.unaryExpr([](const int value) { return static_cast<std::uint8_t>(value & 1); });
}

void Mod2AddRowInto(Mod2Matrix& matrix, const Eigen::Index source, const Eigen::Index destination) {
  matrix.row(destination) = matrix.row(destination).binaryExpr(matrix.row(source), std::bit_xor<std::uint8_t>());
}

Mod2Matrix Mod2HStack(const Mod2Matrix& left, const Mod2Matrix& right) {
  if (left.rows() != right.rows()) {
    throw std::invalid_argument("Mod2HStack: row counts differ");
  }
  Mod2Matrix result(left.rows(), left.cols() + right.cols());
  result << left, right;
  return result;
}

Mod2Matrix Mod2VStack(const Mod2Matrix& top, const Mod2Matrix& bottom) {
  if (top.cols() != bottom.cols()) {
    throw std::invalid_argument("Mod2VStack: column counts differ");
  }
  Mod2Matrix result(top.rows() + bottom.rows(), top.cols());
  result << top, bottom;
  return result;
}

Mod2Matrix Mod2FromRowAdjacency(const std::size_t rows, const std::size_t columns, const Mod2RowAdjacency& adjacency) {
  if (adjacency.size() != rows) {
    throw std::invalid_argument("Mod2FromRowAdjacency: adjacency does not have one entry per row");
  }
  Mod2Matrix result = Mod2Matrix::Zero(ToIndex(rows), ToIndex(columns));
  for (std::size_t row = 0; row < rows; ++row) {
    for (const std::size_t column : adjacency[row]) {
      if (column >= columns) {
        throw std::out_of_range("Mod2FromRowAdjacency: column index out of range");
      }
      result(ToIndex(row), ToIndex(column)) ^= 1;
    }
  }
  return result;
}

Mod2RowAdjacency Mod2ToRowAdjacency(const Mod2Matrix& matrix) {
  Mod2RowAdjacency adjacency(ToSize(matrix.rows()));
  for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
    for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
      if (matrix(row, column) != 0) {
        adjacency[ToSize(row)].push_back(ToSize(column));
      }
    }
  }
  return adjacency;
}

Mod2RowEchelonResult Mod2RowEchelon(const Mod2Matrix& matrix, const bool full) {
  Mod2RequireBinary(matrix, "Mod2RowEchelon");
  const Eigen::Index rowCount = matrix.rows();
  const Eigen::Index columnCount = matrix.cols();
  Mod2RowEchelonResult result{matrix, 0, Mod2Identity(ToSize(rowCount)), {}};
  if (rowCount == 0) {
    return result;
  }

  Eigen::Index pivotRow = 0;
  for (Eigen::Index column = 0; column < columnCount; ++column) {
    // Bring a one into the pivot row from the first row below it that has one in this column.
    if (result.echelon(pivotRow, column) != 1) {
      for (Eigen::Index candidate = pivotRow + 1; candidate < rowCount; ++candidate) {
        if (result.echelon(candidate, column) == 1) {
          SwapRows(result.echelon, candidate, pivotRow);
          SwapRows(result.transform, candidate, pivotRow);
          break;
        }
      }
    }
    if (result.echelon(pivotRow, column) == 1) {
      const Eigen::Index first = (full ? 0 : pivotRow + 1);
      for (Eigen::Index row = first; row < rowCount; ++row) {
        if (row != pivotRow && result.echelon(row, column) != 0) {
          Mod2AddRowInto(result.echelon, pivotRow, row);
          Mod2AddRowInto(result.transform, pivotRow, row);
        }
      }
      result.pivotColumns.push_back(ToSize(column));
      ++pivotRow;
    }
    if (pivotRow >= rowCount) {
      break;
    }
  }
  result.rank = ToSize(pivotRow);
  return result;
}

Mod2ReducedRowEchelonResult Mod2ReducedRowEchelon(const Mod2Matrix& matrix) {
  const Mod2RowEchelonResult echelon = Mod2RowEchelon(matrix);
  const Eigen::Index columnCount = matrix.cols();

  // Pivot columns first, then the rest in their original order.
  std::vector<std::size_t> order = echelon.pivotColumns;
  for (std::size_t column = 0; column < ToSize(columnCount); ++column) {
    if (std::find(echelon.pivotColumns.begin(), echelon.pivotColumns.end(), column) == echelon.pivotColumns.end()) {
      order.push_back(column);
    }
  }
  Mod2Matrix columnTransform = Mod2Matrix::Zero(columnCount, columnCount);
  for (std::size_t position = 0; position < order.size(); ++position) {
    columnTransform(ToIndex(order[position]), ToIndex(position)) = 1;
  }

  Mod2RowEchelonResult reduced = Mod2RowEchelon(Mod2Multiply(matrix, columnTransform), true);
  return {std::move(reduced.echelon), echelon.rank, std::move(reduced.transform), std::move(columnTransform)};
}

std::size_t Mod2Rank(const Mod2Matrix& matrix) {
  return Mod2RowEchelon(matrix).rank;
}

Mod2Matrix Mod2Nullspace(const Mod2Matrix& matrix) {
  Mod2RequireBinary(matrix, "Mod2Nullspace");
  const Mod2Matrix transpose = matrix.transpose();
  const Mod2RowEchelonResult echelon = Mod2RowEchelon(transpose);
  return echelon.transform.bottomRows(transpose.rows() - ToIndex(echelon.rank));
}

Mod2Matrix Mod2Kernel(const Mod2Matrix& matrix) {
  return Mod2Nullspace(matrix);
}

std::vector<std::size_t> Mod2PivotRows(const Mod2Matrix& matrix) {
  Mod2RequireBinary(matrix, "Mod2PivotRows");
  return Mod2RowEchelon(matrix.transpose()).pivotColumns;
}

Mod2Matrix Mod2RowBasis(const Mod2Matrix& matrix) {
  const std::vector<std::size_t> pivots = Mod2PivotRows(matrix);
  Mod2Matrix basis(ToIndex(pivots.size()), matrix.cols());
  for (std::size_t index = 0; index < pivots.size(); ++index) {
    basis.row(ToIndex(index)) = matrix.row(ToIndex(pivots[index]));
  }
  return basis;
}

Mod2Matrix Mod2RowSpan(const Mod2Matrix& matrix) {
  Mod2RequireBinary(matrix, "Mod2RowSpan");
  const std::size_t rowCount = ToSize(matrix.rows());
  if (rowCount > MOD2_ROW_SPAN_MAX_ROWS) {
    throw std::length_error("Mod2RowSpan: too many rows to enumerate the span");
  }
  const std::size_t combinations = std::size_t{1} << rowCount;
  Mod2Matrix span = Mod2Matrix::Zero(ToIndex(combinations), matrix.cols());
  for (std::size_t combination = 1; combination < combinations; ++combination) {
    // Row `combination` adds input row `lowest` to the combination with that bit cleared.
    const std::size_t lowest = static_cast<std::size_t>(std::countr_zero(combination));
    const std::size_t previous = combination & (combination - 1);
    span.row(ToIndex(combination)) =
        span.row(ToIndex(previous)).binaryExpr(matrix.row(ToIndex(lowest)), std::bit_xor<std::uint8_t>());
  }
  return span;
}

Mod2Matrix Mod2RowComplementBasis(const Mod2Matrix& matrix) {
  Mod2RequireBinary(matrix, "Mod2RowComplementBasis");
  const Eigen::Index columnCount = matrix.cols();
  const Mod2Matrix augmented = Mod2HStack(matrix.transpose(), Mod2Identity(ToSize(columnCount)));
  const Mod2RowEchelonResult echelon = Mod2RowEchelon(augmented);
  std::vector<std::size_t> unitPositions;
  for (const std::size_t pivot : echelon.pivotColumns) {
    if (pivot >= ToSize(matrix.rows())) {
      unitPositions.push_back(pivot - ToSize(matrix.rows()));
    }
  }
  Mod2Matrix basis = Mod2Matrix::Zero(ToIndex(unitPositions.size()), columnCount);
  for (std::size_t index = 0; index < unitPositions.size(); ++index) {
    basis(ToIndex(index), ToIndex(unitPositions[index])) = 1;
  }
  return basis;
}

Mod2Matrix Mod2Inverse(const Mod2Matrix& matrix) {
  const Mod2RowEchelonResult echelon = Mod2RowEchelon(matrix, true);
  const std::size_t rowCount = ToSize(matrix.rows());
  const std::size_t columnCount = ToSize(matrix.cols());
  if (rowCount == columnCount && echelon.rank == rowCount) {
    return echelon.transform;
  }
  if (rowCount > echelon.rank && columnCount == echelon.rank) {
    // With full column rank the echelon form is [I; 0], so its transpose selects the left inverse.
    return Mod2Multiply(echelon.echelon.transpose(), echelon.transform);
  }
  throw std::invalid_argument("Mod2Inverse: the matrix must be full-rank square or rectangular with full column rank");
}

Mod2PluDecomposition::Mod2PluDecomposition(const Mod2Matrix& matrix) {
  Mod2RequireBinary(matrix, "Mod2PluDecomposition");
  const Eigen::Index rowCount = matrix.rows();
  const Eigen::Index columnCount = matrix.cols();
  upper = matrix;
  lower = Mod2Matrix::Zero(rowCount, rowCount);
  rowOrder.resize(ToSize(rowCount));
  for (std::size_t row = 0; row < rowOrder.size(); ++row) {
    rowOrder[row] = row;
  }

  Eigen::Index rank = 0;
  for (Eigen::Index column = 0; column < columnCount && rank < rowCount; ++column) {
    Eigen::Index pivot = rank;
    while (pivot < rowCount && upper(pivot, column) == 0) {
      ++pivot;
    }
    if (pivot == rowCount) {
      continue;
    }
    // Swap the pivot into place; only the multipliers already recorded in L move with it.
    SwapRows(upper, pivot, rank);
    lower.row(pivot).head(rank).swap(lower.row(rank).head(rank));
    std::swap(rowOrder[ToSize(pivot)], rowOrder[ToSize(rank)]);
    lower(rank, rank) = 1;
    for (Eigen::Index row = rank + 1; row < rowCount; ++row) {
      if (upper(row, column) != 0) {
        Mod2AddRowInto(upper, rank, row);
        lower(row, rank) = 1;
      }
    }
    pivotColumns.push_back(ToSize(column));
    ++rank;
  }
}

bool Mod2PluDecomposition::ForwardSubstitute(const Mod2Vector& y, Mod2Vector& b) const {
  const Eigen::Index rank = ToIndex(pivotColumns.size());
  b = Mod2Vector::Zero(rank);
  for (Eigen::Index row = 0; row < upper.rows(); ++row) {
    std::uint8_t sum = y(ToIndex(rowOrder[ToSize(row)]));
    for (Eigen::Index column = 0; column < std::min(row, rank); ++column) {
      sum ^= static_cast<std::uint8_t>(lower(row, column) & b(column));
    }
    if (row < rank) {
      b(row) = sum;
    } else if (sum != 0) {
      return false;
    }
  }
  return true;
}

bool Mod2PluDecomposition::InImage(const Mod2Vector& y) const {
  if (y.rows() != upper.rows()) {
    throw std::invalid_argument("Mod2PluDecomposition::InImage: y has the wrong length");
  }
  RequireBinaryVector(y, "Mod2PluDecomposition::InImage");
  Mod2Vector b;
  return ForwardSubstitute(y, b);
}

Mod2Vector Mod2PluDecomposition::LuSolve(const Mod2Vector& y) const {
  if (y.rows() != upper.rows()) {
    throw std::invalid_argument("Mod2PluDecomposition::LuSolve: y has the wrong length");
  }
  RequireBinaryVector(y, "Mod2PluDecomposition::LuSolve");
  Mod2Vector b;
  if (!ForwardSubstitute(y, b)) {
    throw std::invalid_argument("Mod2PluDecomposition::LuSolve: y is not in the image of the matrix");
  }
  // Back-substitute U x = b; each pivot variable depends only on variables in later columns.
  Mod2Vector x = Mod2Vector::Zero(upper.cols());
  for (Eigen::Index row = ToIndex(pivotColumns.size()) - 1; row >= 0; --row) {
    const Eigen::Index pivot = ToIndex(pivotColumns[ToSize(row)]);
    std::uint8_t sum = b(row);
    for (Eigen::Index column = pivot + 1; column < upper.cols(); ++column) {
      sum ^= static_cast<std::uint8_t>(upper(row, column) & x(column));
    }
    x(pivot) = sum;
  }
  return x;
}

const Mod2Matrix& Mod2PluDecomposition::L() const {
  return lower;
}

const Mod2Matrix& Mod2PluDecomposition::U() const {
  return upper;
}

Mod2Matrix Mod2PluDecomposition::P() const {
  Mod2Matrix permutation = Mod2Matrix::Zero(upper.rows(), upper.rows());
  for (std::size_t position = 0; position < rowOrder.size(); ++position) {
    permutation(ToIndex(rowOrder[position]), ToIndex(position)) = 1;
  }
  return permutation;
}

std::size_t Mod2PluDecomposition::Rank() const {
  return pivotColumns.size();
}

const std::vector<std::size_t>& Mod2PluDecomposition::Pivots() const {
  return pivotColumns;
}

Mod2CodeDistanceEstimate Mod2EstimateCodeDistance(
    const Mod2Matrix& parityCheck,
    const double timeoutSeconds,
    const std::size_t wordsToSave,
    const std::uint64_t seed) {
  if (!(timeoutSeconds >= 0.0)) {
    throw std::invalid_argument("Mod2EstimateCodeDistance: timeout must be nonnegative");
  }
  const Mod2Matrix kernel = Mod2Nullspace(parityCheck);
  Mod2CodeDistanceEstimate estimate;
  LowWeightWords kept(wordsToSave);
  if (kernel.rows() == 0) {
    estimate.minWeightWords = kept.ToMatrix(parityCheck.cols());
    return estimate;
  }

  int minimum = std::numeric_limits<int>::max();
  for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
    const Mod2Vector word = kernel.row(row).transpose();
    const int weight = Weight(word);
    minimum = std::min(minimum, weight);
    kept.Offer(word, weight);
  }

  const double sampleProbability = 2.0 / static_cast<double>(kernel.rows());
  std::mt19937_64 engine(seed);
  std::bernoulli_distribution include(std::min(1.0, sampleProbability));
  const auto start = std::chrono::steady_clock::now();
  do {
    ++estimate.samplesSearched;
    Mod2Vector word = Mod2Vector::Zero(kernel.cols());
    for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
      if (include(engine)) {
        word = word.binaryExpr(kernel.row(row).transpose(), std::bit_xor<std::uint8_t>());
      }
    }
    const int weight = Weight(word);
    if (weight > 0) {
      minimum = std::min(minimum, weight);
      kept.Offer(word, weight);
    }
  } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < timeoutSeconds);

  estimate.minDistance = minimum;
  estimate.minWeightWords = kept.ToMatrix(kernel.cols());
  return estimate;
}

int Mod2ComputeExactCodeDistance(const Mod2Matrix& parityCheck) {
  const Mod2Matrix kernel = Mod2Nullspace(parityCheck);
  const std::size_t dimension = ToSize(kernel.rows());
  if (dimension == 0) {
    return -1;
  }
  if (dimension > MOD2_EXACT_DISTANCE_MAX_DIMENSION) {
    throw std::length_error("Mod2ComputeExactCodeDistance: kernel dimension too large to enumerate");
  }
  // Gray-code order: each step adds the basis row at the lowest set bit of the step index.
  Mod2Vector word = Mod2Vector::Zero(kernel.cols());
  int weight = 0;
  int minimum = std::numeric_limits<int>::max();
  const std::uint64_t combinations = std::uint64_t{1} << dimension;
  for (std::uint64_t step = 1; step < combinations; ++step) {
    const Eigen::Index row = std::countr_zero(step);
    for (Eigen::Index column = 0; column < kernel.cols(); ++column) {
      if (kernel(row, column) != 0) {
        word(column) ^= 1;
        weight += (word(column) != 0) ? 1 : -1;
      }
    }
    minimum = std::min(minimum, weight);
  }
  return minimum;
}
