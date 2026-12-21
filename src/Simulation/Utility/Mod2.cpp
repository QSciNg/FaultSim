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

namespace Mod2 {

  namespace {

    ////////////////////////////////////////////////////////////
    /// @brief Converts an Eigen index to std::size_t; Eigen sizes are never negative.
    ///
    /// @param index Eigen row or column count or index.
    /// @return The same value as std::size_t.
    ////////////////////////////////////////////////////////////
    std::size_t ToSize(const Eigen::Index index) {
      return static_cast<std::size_t>(index);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Converts a std::size_t to an Eigen index.
    ///
    /// @param value Count or index that fits a matrix dimension.
    /// @return The same value as Eigen::Index.
    ////////////////////////////////////////////////////////////
    Eigen::Index ToIndex(const std::size_t value) {
      return static_cast<Eigen::Index>(value);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Throws unless every entry of @p vector is zero or one.
    ///
    /// @param vector Vector to check.
    /// @param context Caller name used in the error message.
    /// @throws std::invalid_argument If an entry is neither zero nor one.
    ////////////////////////////////////////////////////////////
    void RequireBinaryVector(const Vector& vector, const std::string& context) {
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
    void SwapRows(Matrix& matrix, const Eigen::Index first, const Eigen::Index second) {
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
    int Weight(const Vector& vector) {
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
        void Offer(const Vector& word, const int weight) {
          if (capacity == 0 || (words.size() == capacity && weight >= words.back().first)) {
            return;
          }
          for (const auto& [keptWeight, kept] : words) {
            if (keptWeight == weight && kept == word) {
              return;
            }
          }
          const auto position =
              std::upper_bound(words.begin(), words.end(), weight, [](const int value, const auto& entry) {
                return value < entry.first;
              });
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
        Matrix ToMatrix(const Eigen::Index columns) const {
          Matrix result(ToIndex(words.size()), columns);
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
        std::vector<std::pair<int, Vector>> words;
    };

  }  // namespace

  void RequireBinary(const Matrix& matrix, const std::string& context) {
    if ((matrix.array() > 1).any()) {
      throw std::invalid_argument(context + ": matrix entries must be 0 or 1");
    }
  }

  Matrix Identity(const std::size_t size) {
    return Matrix::Identity(ToIndex(size), ToIndex(size));
  }

  Matrix Multiply(const Matrix& left, const Matrix& right) {
    if (left.cols() != right.rows()) {
      throw std::invalid_argument("Mod2::Multiply: inner dimensions differ");
    }
    const Eigen::MatrixXi product = left.cast<int>() * right.cast<int>();
    return product.unaryExpr([](const int value) { return static_cast<std::uint8_t>(value & 1); });
  }

  Vector MultiplyVector(const Matrix& matrix, const Vector& vector) {
    if (matrix.cols() != vector.rows()) {
      throw std::invalid_argument("Mod2::MultiplyVector: matrix columns and vector length differ");
    }
    const Eigen::VectorXi product = matrix.cast<int>() * vector.cast<int>();
    return product.unaryExpr([](const int value) { return static_cast<std::uint8_t>(value & 1); });
  }

  void AddRowInto(Matrix& matrix, const Eigen::Index source, const Eigen::Index destination) {
    matrix.row(destination) = matrix.row(destination).binaryExpr(matrix.row(source), std::bit_xor<std::uint8_t>());
  }

  Matrix HStack(const Matrix& left, const Matrix& right) {
    if (left.rows() != right.rows()) {
      throw std::invalid_argument("Mod2::HStack: row counts differ");
    }
    Matrix result(left.rows(), left.cols() + right.cols());
    result << left, right;
    return result;
  }

  Matrix VStack(const Matrix& top, const Matrix& bottom) {
    if (top.cols() != bottom.cols()) {
      throw std::invalid_argument("Mod2::VStack: column counts differ");
    }
    Matrix result(top.rows() + bottom.rows(), top.cols());
    result << top, bottom;
    return result;
  }

  Matrix FromRowAdjacency(const std::size_t rows, const std::size_t columns, const RowAdjacency& adjacency) {
    if (adjacency.size() != rows) {
      throw std::invalid_argument("Mod2::FromRowAdjacency: adjacency does not have one entry per row");
    }
    Matrix result = Matrix::Zero(ToIndex(rows), ToIndex(columns));
    for (std::size_t row = 0; row < rows; ++row) {
      for (const std::size_t column : adjacency[row]) {
        if (column >= columns) {
          throw std::out_of_range("Mod2::FromRowAdjacency: column index out of range");
        }
        result(ToIndex(row), ToIndex(column)) ^= 1;
      }
    }
    return result;
  }

  RowAdjacency ToRowAdjacency(const Matrix& matrix) {
    RowAdjacency adjacency(ToSize(matrix.rows()));
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
      for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
        if (matrix(row, column) != 0) {
          adjacency[ToSize(row)].push_back(ToSize(column));
        }
      }
    }
    return adjacency;
  }

  RowEchelonResult RowEchelon(const Matrix& matrix, const bool full) {
    RequireBinary(matrix, "Mod2::RowEchelon");
    const Eigen::Index rowCount = matrix.rows();
    const Eigen::Index columnCount = matrix.cols();
    RowEchelonResult result{matrix, 0, Identity(ToSize(rowCount)), {}};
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
            AddRowInto(result.echelon, pivotRow, row);
            AddRowInto(result.transform, pivotRow, row);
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

  ReducedRowEchelonResult ReducedRowEchelon(const Matrix& matrix) {
    const RowEchelonResult echelon = RowEchelon(matrix);
    const Eigen::Index columnCount = matrix.cols();

    // Pivot columns first, then the rest in their original order.
    std::vector<std::size_t> order = echelon.pivotColumns;
    for (std::size_t column = 0; column < ToSize(columnCount); ++column) {
      if (std::find(echelon.pivotColumns.begin(), echelon.pivotColumns.end(), column) == echelon.pivotColumns.end()) {
        order.push_back(column);
      }
    }
    Matrix columnTransform = Matrix::Zero(columnCount, columnCount);
    for (std::size_t position = 0; position < order.size(); ++position) {
      columnTransform(ToIndex(order[position]), ToIndex(position)) = 1;
    }

    RowEchelonResult reduced = RowEchelon(Multiply(matrix, columnTransform), true);
    return {std::move(reduced.echelon), echelon.rank, std::move(reduced.transform), std::move(columnTransform)};
  }

  std::size_t Rank(const Matrix& matrix) {
    return RowEchelon(matrix).rank;
  }

  Matrix Nullspace(const Matrix& matrix) {
    RequireBinary(matrix, "Mod2::Nullspace");
    const Matrix transpose = matrix.transpose();
    const RowEchelonResult echelon = RowEchelon(transpose);
    return echelon.transform.bottomRows(transpose.rows() - ToIndex(echelon.rank));
  }

  Matrix Kernel(const Matrix& matrix) {
    return Nullspace(matrix);
  }

  std::vector<std::size_t> PivotRows(const Matrix& matrix) {
    RequireBinary(matrix, "Mod2::PivotRows");
    return RowEchelon(matrix.transpose()).pivotColumns;
  }

  Matrix RowBasis(const Matrix& matrix) {
    const std::vector<std::size_t> pivots = PivotRows(matrix);
    Matrix basis(ToIndex(pivots.size()), matrix.cols());
    for (std::size_t index = 0; index < pivots.size(); ++index) {
      basis.row(ToIndex(index)) = matrix.row(ToIndex(pivots[index]));
    }
    return basis;
  }

  Matrix RowSpan(const Matrix& matrix) {
    RequireBinary(matrix, "Mod2::RowSpan");
    const std::size_t rowCount = ToSize(matrix.rows());
    if (rowCount > ROW_SPAN_MAX_ROWS) {
      throw std::length_error("Mod2::RowSpan: too many rows to enumerate the span");
    }
    const std::size_t combinations = std::size_t{1} << rowCount;
    Matrix span = Matrix::Zero(ToIndex(combinations), matrix.cols());
    for (std::size_t combination = 1; combination < combinations; ++combination) {
      // Row `combination` adds input row `lowest` to the combination with that bit cleared.
      const std::size_t lowest = static_cast<std::size_t>(std::countr_zero(combination));
      const std::size_t previous = combination & (combination - 1);
      span.row(ToIndex(combination)) =
          span.row(ToIndex(previous)).binaryExpr(matrix.row(ToIndex(lowest)), std::bit_xor<std::uint8_t>());
    }
    return span;
  }

  Matrix RowComplementBasis(const Matrix& matrix) {
    RequireBinary(matrix, "Mod2::RowComplementBasis");
    const Eigen::Index columnCount = matrix.cols();
    const Matrix augmented = HStack(matrix.transpose(), Identity(ToSize(columnCount)));
    const RowEchelonResult echelon = RowEchelon(augmented);
    std::vector<std::size_t> unitPositions;
    for (const std::size_t pivot : echelon.pivotColumns) {
      if (pivot >= ToSize(matrix.rows())) {
        unitPositions.push_back(pivot - ToSize(matrix.rows()));
      }
    }
    Matrix basis = Matrix::Zero(ToIndex(unitPositions.size()), columnCount);
    for (std::size_t index = 0; index < unitPositions.size(); ++index) {
      basis(ToIndex(index), ToIndex(unitPositions[index])) = 1;
    }
    return basis;
  }

  Matrix Inverse(const Matrix& matrix) {
    const RowEchelonResult echelon = RowEchelon(matrix, true);
    const std::size_t rowCount = ToSize(matrix.rows());
    const std::size_t columnCount = ToSize(matrix.cols());
    if (rowCount == columnCount && echelon.rank == rowCount) {
      return echelon.transform;
    }
    if (rowCount > echelon.rank && columnCount == echelon.rank) {
      // With full column rank the echelon form is [I; 0], so its transpose selects the left inverse.
      return Multiply(echelon.echelon.transpose(), echelon.transform);
    }
    throw std::invalid_argument(
        "Mod2::Inverse: the matrix must be full-rank square or rectangular with full column rank");
  }

  PluDecomposition::PluDecomposition(const Matrix& matrix) {
    RequireBinary(matrix, "Mod2::PluDecomposition");
    const Eigen::Index rowCount = matrix.rows();
    const Eigen::Index columnCount = matrix.cols();
    upper = matrix;
    lower = Matrix::Zero(rowCount, rowCount);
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
          AddRowInto(upper, rank, row);
          lower(row, rank) = 1;
        }
      }
      pivotColumns.push_back(ToSize(column));
      ++rank;
    }
  }

  bool PluDecomposition::ForwardSubstitute(const Vector& y, Vector& b) const {
    const Eigen::Index rank = ToIndex(pivotColumns.size());
    b = Vector::Zero(rank);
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

  bool PluDecomposition::InImage(const Vector& y) const {
    if (y.rows() != upper.rows()) {
      throw std::invalid_argument("Mod2::PluDecomposition::InImage: y has the wrong length");
    }
    RequireBinaryVector(y, "Mod2::PluDecomposition::InImage");
    Vector b;
    return ForwardSubstitute(y, b);
  }

  Vector PluDecomposition::LuSolve(const Vector& y) const {
    if (y.rows() != upper.rows()) {
      throw std::invalid_argument("Mod2::PluDecomposition::LuSolve: y has the wrong length");
    }
    RequireBinaryVector(y, "Mod2::PluDecomposition::LuSolve");
    Vector b;
    if (!ForwardSubstitute(y, b)) {
      throw std::invalid_argument("Mod2::PluDecomposition::LuSolve: y is not in the image of the matrix");
    }
    // Back-substitute U x = b; each pivot variable depends only on variables in later columns.
    Vector x = Vector::Zero(upper.cols());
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

  const Matrix& PluDecomposition::L() const {
    return lower;
  }

  const Matrix& PluDecomposition::U() const {
    return upper;
  }

  Matrix PluDecomposition::P() const {
    Matrix permutation = Matrix::Zero(upper.rows(), upper.rows());
    for (std::size_t position = 0; position < rowOrder.size(); ++position) {
      permutation(ToIndex(rowOrder[position]), ToIndex(position)) = 1;
    }
    return permutation;
  }

  std::size_t PluDecomposition::Rank() const {
    return pivotColumns.size();
  }

  const std::vector<std::size_t>& PluDecomposition::Pivots() const {
    return pivotColumns;
  }

  CodeDistanceEstimate EstimateCodeDistance(
      const Matrix& parityCheck,
      const double timeoutSeconds,
      const std::size_t wordsToSave,
      const std::uint64_t seed) {
    if (!(timeoutSeconds >= 0.0)) {
      throw std::invalid_argument("Mod2::EstimateCodeDistance: timeout must be nonnegative");
    }
    const Matrix kernel = Nullspace(parityCheck);
    CodeDistanceEstimate estimate;
    LowWeightWords kept(wordsToSave);
    if (kernel.rows() == 0) {
      estimate.minWeightWords = kept.ToMatrix(parityCheck.cols());
      return estimate;
    }

    int minimum = std::numeric_limits<int>::max();
    for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
      const Vector word = kernel.row(row).transpose();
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
      Vector word = Vector::Zero(kernel.cols());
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

  int ComputeExactCodeDistance(const Matrix& parityCheck) {
    const Matrix kernel = Nullspace(parityCheck);
    const std::size_t dimension = ToSize(kernel.rows());
    if (dimension == 0) {
      return -1;
    }
    if (dimension > EXACT_DISTANCE_MAX_DIMENSION) {
      throw std::length_error("Mod2::ComputeExactCodeDistance: kernel dimension too large to enumerate");
    }
    // Gray-code order: each step adds the basis row at the lowest set bit of the step index.
    Vector word = Vector::Zero(kernel.cols());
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

}  // namespace Mod2
