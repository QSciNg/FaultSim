////////////////////////////////////////////////////////////
/// @file Mod2.hpp
/// @brief Dense linear algebra over GF(2), ported from the @c ldpc.mod2 Python module.
///
/// Provides row reduction, rank, kernels, row bases and complements, inverses, PLU decomposition with
/// linear solves, and code-distance search for binary matrices. The functions follow the names and
/// results of @c ldpc.mod2 (Roffe et al.) so that code written against the Python library ports
/// directly; differences are noted on each function. Nothing here depends on the ldpc package.
///
/// Matrices are dense row-major @c Eigen::Matrix objects with @c std::uint8_t entries that must be
/// zero or one. Eigen's own decompositions (@c rank(), @c FullPivLU, @c inverse()) work over the reals
/// and give wrong answers modulo two, so never call them on these matrices; use the functions below.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MOD2_HPP
#define MOD2_HPP

#include <Eigen/Dense>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace Mod2 {

  ////////////////////////////////////////////////////////////
  /// @brief Dense binary matrix; every entry is zero or one.
  ////////////////////////////////////////////////////////////
  using Matrix = Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  ////////////////////////////////////////////////////////////
  /// @brief Dense binary column vector; every entry is zero or one.
  ////////////////////////////////////////////////////////////
  using Vector = Eigen::Matrix<std::uint8_t, Eigen::Dynamic, 1>;

  ////////////////////////////////////////////////////////////
  /// @brief Sparse row-adjacency (compressed sparse row) form: entry i lists the columns holding a one in row i.
  ////////////////////////////////////////////////////////////
  using RowAdjacency = std::vector<std::vector<std::size_t>>;

  ////////////////////////////////////////////////////////////
  /// @struct RowEchelonResult
  /// @brief Output of RowEchelon(), in the order of @c ldpc.mod2.row_echelon.
  ////////////////////////////////////////////////////////////
  struct RowEchelonResult {
      ////////////////////////////////////////////////////////////
      /// @brief Row echelon form of the input.
      ////////////////////////////////////////////////////////////
      Matrix echelon;

      ////////////////////////////////////////////////////////////
      /// @brief Rank of the input over GF(2).
      ////////////////////////////////////////////////////////////
      std::size_t rank = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Invertible row transformation T with T * input = echelon (mod 2).
      ////////////////////////////////////////////////////////////
      Matrix transform;

      ////////////////////////////////////////////////////////////
      /// @brief Pivot column of each nonzero echelon row, in increasing order.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> pivotColumns;
  };

  ////////////////////////////////////////////////////////////
  /// @struct ReducedRowEchelonResult
  /// @brief Output of ReducedRowEchelon(), in the order of @c ldpc.mod2.reduced_row_echelon.
  ////////////////////////////////////////////////////////////
  struct ReducedRowEchelonResult {
      ////////////////////////////////////////////////////////////
      /// @brief Reduced form [I, A] of the column-permuted input; zero rows follow the identity block.
      ////////////////////////////////////////////////////////////
      Matrix reduced;

      ////////////////////////////////////////////////////////////
      /// @brief Rank of the input over GF(2).
      ////////////////////////////////////////////////////////////
      std::size_t rank = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Row transformation R with R * input * columnTransform = reduced (mod 2).
      ////////////////////////////////////////////////////////////
      Matrix rowTransform;

      ////////////////////////////////////////////////////////////
      /// @brief Column permutation Q that moves the pivot columns to the front.
      ////////////////////////////////////////////////////////////
      Matrix columnTransform;
  };

  ////////////////////////////////////////////////////////////
  /// @struct CodeDistanceEstimate
  /// @brief Output of EstimateCodeDistance(), in the order of @c ldpc.mod2.estimate_code_distance.
  ////////////////////////////////////////////////////////////
  struct CodeDistanceEstimate {
      ////////////////////////////////////////////////////////////
      /// @brief Smallest nonzero codeword weight found; -1 when the code has no nonzero codeword.
      ////////////////////////////////////////////////////////////
      int minDistance = -1;

      ////////////////////////////////////////////////////////////
      /// @brief Number of random kernel combinations drawn.
      ////////////////////////////////////////////////////////////
      std::size_t samplesSearched = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Distinct lowest-weight codewords found, one per row, in increasing weight.
      ////////////////////////////////////////////////////////////
      Matrix minWeightWords;
  };

  ////////////////////////////////////////////////////////////
  /// @brief Throws unless every entry of @p matrix is zero or one.
  ///
  /// @param matrix Matrix to check.
  /// @param context Caller name used in the error message.
  /// @throws std::invalid_argument If an entry is neither zero nor one.
  ////////////////////////////////////////////////////////////
  void RequireBinary(const Matrix& matrix, const std::string& context);

  ////////////////////////////////////////////////////////////
  /// @brief Returns the n x n identity matrix.
  ///
  /// @param size Number of rows and columns.
  /// @return Identity matrix.
  ////////////////////////////////////////////////////////////
  Matrix Identity(std::size_t size);

  ////////////////////////////////////////////////////////////
  /// @brief Multiplies two binary matrices modulo two.
  ///
  /// @param left Left factor.
  /// @param right Right factor; its row count must equal the column count of @p left.
  /// @return The product reduced modulo two.
  /// @throws std::invalid_argument If the inner dimensions differ.
  ////////////////////////////////////////////////////////////
  Matrix Multiply(const Matrix& left, const Matrix& right);

  ////////////////////////////////////////////////////////////
  /// @brief Multiplies a binary matrix by a binary vector modulo two.
  ///
  /// @param matrix Left factor.
  /// @param vector Right factor; its length must equal the column count of @p matrix.
  /// @return The product reduced modulo two.
  /// Only an exact Mod2::Vector selects this overload, so that an Eigen expression such as a transpose always selects
  /// the matrix product.
  ///
  /// @throws std::invalid_argument If the dimensions differ.
  ////////////////////////////////////////////////////////////
  Vector MultiplyVector(const Matrix& matrix, const Vector& vector);

  template <typename VectorType>
    requires std::same_as<std::remove_cvref_t<VectorType>, Vector>
  Vector Multiply(const Matrix& matrix, const VectorType& vector) {
    return MultiplyVector(matrix, vector);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Adds row @p source into row @p destination modulo two (destination ^= source).
  ///
  /// @param matrix Matrix updated in place.
  /// @param source Row added.
  /// @param destination Row changed.
  ////////////////////////////////////////////////////////////
  void AddRowInto(Matrix& matrix, Eigen::Index source, Eigen::Index destination);

  ////////////////////////////////////////////////////////////
  /// @brief Places two matrices side by side.
  ///
  /// @param left Left block.
  /// @param right Right block; must have the row count of @p left.
  /// @return [left | right].
  /// @throws std::invalid_argument If the row counts differ.
  ////////////////////////////////////////////////////////////
  Matrix HStack(const Matrix& left, const Matrix& right);

  ////////////////////////////////////////////////////////////
  /// @brief Stacks two matrices vertically.
  ///
  /// @param top Upper block.
  /// @param bottom Lower block; must have the column count of @p top.
  /// @return [top; bottom].
  /// @throws std::invalid_argument If the column counts differ.
  ////////////////////////////////////////////////////////////
  Matrix VStack(const Matrix& top, const Matrix& bottom);

  ////////////////////////////////////////////////////////////
  /// @brief Builds a dense matrix from its row-adjacency form.
  ///
  /// Repeated column indices in one row cancel modulo two.
  ///
  /// @param rows Row count; must equal @p adjacency.size().
  /// @param columns Column count.
  /// @param adjacency Column indices of the ones in each row.
  /// @return Dense matrix.
  /// @throws std::invalid_argument If @p adjacency does not have @p rows entries.
  /// @throws std::out_of_range If a column index is not below @p columns.
  ////////////////////////////////////////////////////////////
  Matrix FromRowAdjacency(std::size_t rows, std::size_t columns, const RowAdjacency& adjacency);

  ////////////////////////////////////////////////////////////
  /// @brief Lists the column indices of the ones in each row.
  ///
  /// @param matrix Binary matrix.
  /// @return Row-adjacency form, with increasing column indices in each row.
  ////////////////////////////////////////////////////////////
  RowAdjacency ToRowAdjacency(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Reduces a matrix to row echelon form by Gaussian elimination (@c ldpc.mod2.row_echelon).
  ///
  /// Columns are scanned left to right; the first row at or below the current pivot row with a one becomes the
  /// pivot. Without @p full, ones are eliminated only below each pivot; with it, above and below.
  ///
  /// @param matrix Binary matrix.
  /// @param full Whether to eliminate above the pivots too.
  /// @return Echelon form, rank, transformation and pivot columns.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  RowEchelonResult RowEchelon(const Matrix& matrix, bool full = false);

  ////////////////////////////////////////////////////////////
  /// @brief Reduces a matrix to the form [I, A] after moving pivot columns first (@c ldpc.mod2.reduced_row_echelon).
  ///
  /// @param matrix Binary matrix.
  /// @return Reduced form, rank, row transformation and column permutation.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  ReducedRowEchelonResult ReducedRowEchelon(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Rank over GF(2) (@c ldpc.mod2.rank).
  ///
  /// @param matrix Binary matrix.
  /// @return Rank.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  std::size_t Rank(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Basis of the kernel {x : matrix * x = 0} (@c ldpc.mod2.nullspace).
  ///
  /// Rows of the result are the basis vectors: the last n - rank rows of the transformation that brings the
  /// transpose to echelon form, the same basis @c ldpc.mod2 returns.
  ///
  /// @param matrix Binary m x n matrix.
  /// @return (n - rank) x n matrix whose rows span the kernel.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  Matrix Nullspace(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Same as Nullspace() (@c ldpc.mod2.kernel).
  ///
  /// @param matrix Binary matrix.
  /// @return Kernel basis, one vector per row.
  ////////////////////////////////////////////////////////////
  Matrix Kernel(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Indices of a maximal set of linearly independent rows, chosen greedily from the top
  /// (@c ldpc.mod2.pivot_rows).
  ///
  /// @param matrix Binary matrix.
  /// @return Increasing row indices; their count is the rank.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  std::vector<std::size_t> PivotRows(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief The rows of @p matrix at PivotRows(), a basis of its row space (@c ldpc.mod2.row_basis).
  ///
  /// @param matrix Binary matrix.
  /// @return rank x n matrix of original rows.
  ////////////////////////////////////////////////////////////
  Matrix RowBasis(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Every linear combination of the rows (@c ldpc.mod2.row_span).
  ///
  /// Row i of the result sums the input rows at the set bits of i, so the result has 2^m rows, starting with the
  /// zero vector, and repeats vectors when the rows are dependent.
  ///
  /// @param matrix Binary m x n matrix with m at most @c ROW_SPAN_MAX_ROWS.
  /// @return 2^m x n matrix.
  /// @throws std::invalid_argument If @p matrix is not binary.
  /// @throws std::length_error If @p matrix has more than @c ROW_SPAN_MAX_ROWS rows.
  ////////////////////////////////////////////////////////////
  Matrix RowSpan(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Largest row count RowSpan() accepts; its output has 2^20 rows at this limit.
  ////////////////////////////////////////////////////////////
  inline constexpr std::size_t ROW_SPAN_MAX_ROWS = 20;

  ////////////////////////////////////////////////////////////
  /// @brief Unit vectors that complete the row space of @p matrix to the whole space
  /// (@c ldpc.mod2.row_complement_basis).
  ///
  /// Row reduces [matrix^T | I] and keeps the unit vectors e_j whose identity columns are pivots, so
  /// [RowBasis(matrix); result] is a basis of GF(2)^n.
  ///
  /// @param matrix Binary m x n matrix.
  /// @return (n - rank) x n matrix of unit row vectors, in increasing position.
  /// @throws std::invalid_argument If @p matrix is not binary.
  ////////////////////////////////////////////////////////////
  Matrix RowComplementBasis(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @brief Inverse of a full-rank square matrix, or left inverse of a full-column-rank matrix
  /// (@c ldpc.mod2.inverse).
  ///
  /// @param matrix Binary m x n matrix, square of rank m or with m > n = rank.
  /// @return n x m matrix X with X * matrix = I (mod 2).
  /// @throws std::invalid_argument If @p matrix is not binary or has no such inverse.
  ////////////////////////////////////////////////////////////
  Matrix Inverse(const Matrix& matrix);

  ////////////////////////////////////////////////////////////
  /// @class PluDecomposition
  /// @brief PLU factorization P * L * U = A over GF(2) and linear solves A x = y (@c ldpc.mod2.PluDecomposition).
  ///
  /// L is m x m lower triangular, U is m x n in echelon form and P is an m x m permutation. Pivots are the first
  /// available row in each column, whereas ldpc prefers the sparsest row; the factors can therefore differ from
  /// ldpc's, but the product, rank, pivot columns and solution set are the same.
  ////////////////////////////////////////////////////////////
  class PluDecomposition {
    public:
      ////////////////////////////////////////////////////////////
      /// @brief Factorizes @p matrix.
      ///
      /// @param matrix Binary m x n matrix A.
      /// @throws std::invalid_argument If @p matrix is not binary.
      ////////////////////////////////////////////////////////////
      explicit PluDecomposition(const Matrix& matrix);

      ////////////////////////////////////////////////////////////
      /// @brief Solves A x = y, setting the free (non-pivot) variables to zero.
      ///
      /// Unlike ldpc, which returns an arbitrary vector when no solution exists, this throws.
      ///
      /// @param y Right-hand side of length m.
      /// @return A solution x of length n.
      /// @throws std::invalid_argument If @p y has the wrong length, is not binary, or is not in the image of A.
      ////////////////////////////////////////////////////////////
      Vector LuSolve(const Vector& y) const;

      ////////////////////////////////////////////////////////////
      /// @brief Whether A x = y has a solution.
      ///
      /// @param y Right-hand side of length m.
      /// @return True when @p y lies in the column space of A.
      /// @throws std::invalid_argument If @p y has the wrong length or is not binary.
      ////////////////////////////////////////////////////////////
      bool InImage(const Vector& y) const;

      ////////////////////////////////////////////////////////////
      /// @brief Lower-triangular factor; rows below the rank have no diagonal one.
      ///
      /// @return m x m matrix L.
      ////////////////////////////////////////////////////////////
      const Matrix& L() const;

      ////////////////////////////////////////////////////////////
      /// @brief Echelon factor; rows below the rank are zero.
      ///
      /// @return m x n matrix U.
      ////////////////////////////////////////////////////////////
      const Matrix& U() const;

      ////////////////////////////////////////////////////////////
      /// @brief Row permutation, with P(rowOrder[i], i) = 1.
      ///
      /// @return m x m permutation matrix P.
      ////////////////////////////////////////////////////////////
      Matrix P() const;

      ////////////////////////////////////////////////////////////
      /// @brief Rank of A.
      ///
      /// @return Number of pivots.
      ////////////////////////////////////////////////////////////
      std::size_t Rank() const;

      ////////////////////////////////////////////////////////////
      /// @brief Pivot columns of A in increasing order.
      ///
      /// @return One column index per pivot.
      ////////////////////////////////////////////////////////////
      const std::vector<std::size_t>& Pivots() const;

    private:
      ////////////////////////////////////////////////////////////
      /// @brief Forward-substitutes L b = P^T y over the pivot rows and reports whether the rest is consistent.
      ///
      /// @param y Right-hand side.
      /// @param b Receives the rank leading entries of the forward solution.
      /// @return True when every row below the rank is satisfied.
      ////////////////////////////////////////////////////////////
      bool ForwardSubstitute(const Vector& y, Vector& b) const;

      ////////////////////////////////////////////////////////////
      /// @brief Lower-triangular factor.
      ////////////////////////////////////////////////////////////
      Matrix lower;

      ////////////////////////////////////////////////////////////
      /// @brief Echelon factor.
      ////////////////////////////////////////////////////////////
      Matrix upper;

      ////////////////////////////////////////////////////////////
      /// @brief Original row index placed at each position: row i of L * U is row rowOrder[i] of A.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> rowOrder;

      ////////////////////////////////////////////////////////////
      /// @brief Pivot column of each of the first rank rows of U.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> pivotColumns;
  };

  ////////////////////////////////////////////////////////////
  /// @brief Estimates the minimum distance of the code {x : H x = 0} by random search
  /// (@c ldpc.mod2.estimate_code_distance).
  ///
  /// Draws random combinations of the kernel basis, each basis row included with probability 2 / dim, until
  /// @p timeoutSeconds have passed (at least one draw). Unlike ldpc, the kernel basis rows themselves also count
  /// towards the minimum, the kept words are distinct, and an empty kernel returns -1 at once instead of searching
  /// forever. The result is an upper bound on the distance.
  ///
  /// @param parityCheck Binary parity-check matrix H.
  /// @param timeoutSeconds Search time.
  /// @param wordsToSave Number of lowest-weight codewords to keep.
  /// @param seed Seed of the std::mt19937_64 engine, for reproducible searches.
  /// @return Lowest weight found, draws made and kept codewords.
  /// @throws std::invalid_argument If @p parityCheck is not binary or @p timeoutSeconds is negative.
  ////////////////////////////////////////////////////////////
  CodeDistanceEstimate EstimateCodeDistance(
      const Matrix& parityCheck,
      double timeoutSeconds = 0.025,
      std::size_t wordsToSave = 10,
      std::uint64_t seed = 0);

  ////////////////////////////////////////////////////////////
  /// @brief Exact minimum distance of the code {x : H x = 0}, by enumerating every nonzero codeword
  /// (@c ldpc.mod2.compute_exact_code_distance).
  ///
  /// Visits the 2^k - 1 codewords in Gray-code order, one row addition each.
  ///
  /// @param parityCheck Binary parity-check matrix H whose kernel has dimension k at most
  ///        @c EXACT_DISTANCE_MAX_DIMENSION.
  /// @return Minimum nonzero codeword weight, or -1 when the kernel is trivial.
  /// @throws std::invalid_argument If @p parityCheck is not binary.
  /// @throws std::length_error If the kernel dimension exceeds @c EXACT_DISTANCE_MAX_DIMENSION.
  ////////////////////////////////////////////////////////////
  int ComputeExactCodeDistance(const Matrix& parityCheck);

  ////////////////////////////////////////////////////////////
  /// @brief Largest kernel dimension ComputeExactCodeDistance() enumerates (about 10^9 codewords).
  ////////////////////////////////////////////////////////////
  inline constexpr std::size_t EXACT_DISTANCE_MAX_DIMENSION = 30;

}  // namespace Mod2

#endif  // MOD2_HPP
