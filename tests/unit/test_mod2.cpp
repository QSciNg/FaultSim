////////////////////////////////////////////////////////////
/// @file test_mod2.cpp
/// @brief Tests for the GF(2) linear algebra port of ldpc.mod2.
///
/// This test file checks:
/// - Exact agreement with outputs of the Python ldpc 2.4.1 mod2 module on fixed matrices
/// - The cases of ldpc's python_test/test_mod2.py and the dense C++ tests in cpp_test/
/// - Algebraic identities (rank-nullity, kernel, inverse, PLU and reduced-form invariants) on random matrices
/// - Input validation and the documented differences from ldpc
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Mod2.hpp>

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Builds a binary matrix from nested row literals.
///
/// @param rows Row values, each 0 or 1.
/// @param columns Column count, used when @p rows is empty.
/// @return Matrix with the given entries.
////////////////////////////////////////////////////////////
static Mod2Matrix MakeMatrix(std::initializer_list<std::initializer_list<int>> rows, Eigen::Index columns = -1) {
  const Eigen::Index columnCount = (rows.size() == 0) ? columns : static_cast<Eigen::Index>(rows.begin()->size());
  Mod2Matrix matrix(static_cast<Eigen::Index>(rows.size()), columnCount);
  Eigen::Index row = 0;
  for (const auto& values : rows) {
    Eigen::Index column = 0;
    for (const int value : values) {
      matrix(row, column++) = static_cast<std::uint8_t>(value);
    }
    ++row;
  }
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Parity-check matrix of the length-n repetition code (ldpc gf2codes::rep_code).
///
/// @param n Code length.
/// @return (n - 1) x n matrix with ones at (i, i) and (i, i + 1).
////////////////////////////////////////////////////////////
static Mod2Matrix RepCode(const Eigen::Index n) {
  Mod2Matrix matrix = Mod2Matrix::Zero(n - 1, n);
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    matrix(i, i) = 1;
    matrix(i, i + 1) = 1;
  }
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Parity-check matrix of the cyclic repetition code (ldpc gf2codes::ring_code).
///
/// @param n Code length.
/// @return n x n matrix with ones at (i, i) and (i, (i + 1) mod n).
////////////////////////////////////////////////////////////
static Mod2Matrix RingCode(const Eigen::Index n) {
  Mod2Matrix matrix = Mod2Matrix::Zero(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    matrix(i, i) ^= 1;
    matrix(i, (i + 1) % n) ^= 1;
  }
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Parity-check matrix of the Hamming code of rank r (ldpc gf2codes::hamming_code).
///
/// @param r Number of checks; the length is 2^r - 1.
/// @return r x (2^r - 1) matrix whose column i is the binary expansion of i + 1.
////////////////////////////////////////////////////////////
static Mod2Matrix HammingCode(const int r) {
  const Eigen::Index n = (Eigen::Index{1} << r) - 1;
  Mod2Matrix matrix = Mod2Matrix::Zero(r, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    for (int j = 0; j < r; ++j) {
      if (((i + 1) >> j) & 1) {
        matrix(j, i) = 1;
      }
    }
  }
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Random binary matrix.
///
/// @param rows Row count.
/// @param columns Column count.
/// @param density Probability of each entry being one.
/// @param engine Random engine, advanced by the draws.
/// @return Random matrix.
////////////////////////////////////////////////////////////
static Mod2Matrix RandomMatrix(
    const Eigen::Index rows,
    const Eigen::Index columns,
    const double density,
    std::mt19937_64& engine) {
  std::bernoulli_distribution one(density);
  Mod2Matrix matrix(rows, columns);
  for (Eigen::Index row = 0; row < rows; ++row) {
    for (Eigen::Index column = 0; column < columns; ++column) {
      matrix(row, column) = one(engine) ? 1 : 0;
    }
  }
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Random binary vector.
///
/// @param length Vector length.
/// @param engine Random engine, advanced by the draws.
/// @return Random vector with entries 0 or 1 of equal probability.
////////////////////////////////////////////////////////////
static Mod2Vector RandomVector(const Eigen::Index length, std::mt19937_64& engine) {
  std::bernoulli_distribution one(0.5);
  Mod2Vector vector(length);
  for (Eigen::Index i = 0; i < length; ++i) {
    vector(i) = one(engine) ? 1 : 0;
  }
  return vector;
}

////////////////////////////////////////////////////////////
/// @brief The Hamming(3) matrix used in the ldpc.mod2 docstrings.
///
/// @return 3 x 7 parity-check matrix.
////////////////////////////////////////////////////////////
static Mod2Matrix DocstringHamming() {
  return MakeMatrix({{0, 0, 0, 1, 1, 1, 1}, {0, 1, 1, 0, 0, 1, 1}, {1, 0, 1, 0, 1, 0, 1}});
}

////////////////////////////////////////////////////////////
/// @brief Rank-deficient matrix with a repeated row.
///
/// @return 3 x 3 matrix of rank 2.
////////////////////////////////////////////////////////////
static Mod2Matrix RepeatedRowMatrix() {
  return MakeMatrix({{1, 1, 1}, {1, 1, 1}, {0, 1, 0}});
}

////////////////////////////////////////////////////////////
/// @brief Full-row-rank 6 x 9 matrix drawn by numpy's default_rng(7) when the references were generated.
///
/// @return Fixed 6 x 9 matrix.
////////////////////////////////////////////////////////////
static Mod2Matrix Random6x9Matrix() {
  return MakeMatrix(
      {{1, 1, 1, 1, 1, 1, 1, 0, 0},
       {0, 0, 1, 1, 0, 0, 1, 0, 1},
       {0, 0, 1, 0, 0, 0, 1, 0, 1},
       {0, 0, 1, 1, 1, 1, 1, 1, 1},
       {1, 1, 0, 1, 0, 0, 1, 0, 1},
       {1, 0, 0, 0, 0, 0, 1, 1, 0}});
}

////////////////////////////////////////////////////////////
/// @brief Compares two binary matrices or vectors, checking their shapes before their entries.
///
/// Eigen's operator== requires equal shapes, so EXPECT_EQ cannot report a shape mismatch safely. This predicate also
/// prints both operands as 0/1 digits on failure, where gtest would print raw uint8 bytes.
///
/// @param actual Computed value.
/// @param expected Expected value.
/// @return Success when the shapes and entries agree.
////////////////////////////////////////////////////////////
template <typename ActualType, typename ExpectedType>
static ::testing::AssertionResult SameMatrix(const ActualType& actual, const ExpectedType& expected) {
  const Mod2Matrix left = actual;
  const Mod2Matrix right = expected;
  if (left.rows() == right.rows() && left.cols() == right.cols() && (left.array() == right.array()).all()) {
    return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure() << "actual (" << left.rows() << "x" << left.cols() << "):\n"
                                       << left.cast<int>() << "\nexpected (" << right.rows() << "x" << right.cols()
                                       << "):\n"
                                       << right.cast<int>();
}

////////////////////////////////////////////////////////////
/// @brief Whether every entry of a product is zero modulo two.
///
/// @param matrix Matrix to test.
/// @return True when all entries are zero.
////////////////////////////////////////////////////////////
static bool IsZero(const Mod2Matrix& matrix) {
  return (matrix.array() == 0).all();
}

// ---------------------------------------------------------------------------------------------------------------
// Exact outputs of the Python ldpc 2.4.1 mod2 module on fixed matrices.
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @brief Row echelon form, transform, rank and pivots of the [7,4] Hamming check matrix equal the ldpc output.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnHammingCode) {
  const auto result = Mod2RowEchelon(DocstringHamming());
  EXPECT_EQ(result.rank, 3U);
  EXPECT_TRUE(
      SameMatrix(result.echelon, MakeMatrix({{1, 0, 1, 0, 1, 0, 1}, {0, 1, 1, 0, 0, 1, 1}, {0, 0, 0, 1, 1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(result.transform, MakeMatrix({{0, 0, 1}, {0, 1, 0}, {1, 0, 0}})));
  EXPECT_EQ(result.pivotColumns, (std::vector<std::size_t>{0, 1, 3}));
}

////////////////////////////////////////////////////////////
/// @brief Partial and full elimination of a matrix with a repeated row equal the ldpc output.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnRepeatedRows) {
  const auto partial = Mod2RowEchelon(RepeatedRowMatrix());
  EXPECT_EQ(partial.rank, 2U);
  EXPECT_TRUE(SameMatrix(partial.echelon, MakeMatrix({{1, 1, 1}, {0, 1, 0}, {0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(partial.transform, MakeMatrix({{1, 0, 0}, {0, 0, 1}, {1, 1, 0}})));
  EXPECT_EQ(partial.pivotColumns, (std::vector<std::size_t>{0, 1}));

  const auto full = Mod2RowEchelon(RepeatedRowMatrix(), true);
  EXPECT_TRUE(SameMatrix(full.echelon, MakeMatrix({{1, 0, 1}, {0, 1, 0}, {0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(full.transform, MakeMatrix({{1, 0, 1}, {0, 0, 1}, {1, 1, 0}})));
}

////////////////////////////////////////////////////////////
/// @brief Partial and full elimination of a fixed 6x9 matrix equal the ldpc output.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnRandomMatrix) {
  const auto partial = Mod2RowEchelon(Random6x9Matrix());
  EXPECT_EQ(partial.rank, 6U);
  EXPECT_TRUE(SameMatrix(
      partial.echelon,
      MakeMatrix(
          {{1, 1, 1, 1, 1, 1, 1, 0, 0},
           {0, 1, 1, 1, 1, 1, 0, 1, 0},
           {0, 0, 1, 0, 0, 0, 1, 0, 1},
           {0, 0, 0, 1, 1, 1, 0, 1, 0},
           {0, 0, 0, 0, 1, 1, 1, 0, 0},
           {0, 0, 0, 0, 0, 0, 1, 1, 0}})));
  EXPECT_TRUE(SameMatrix(
      partial.transform,
      MakeMatrix(
          {{1, 0, 0, 0, 0, 0},
           {1, 0, 0, 0, 0, 1},
           {0, 0, 1, 0, 0, 0},
           {0, 0, 1, 1, 0, 0},
           {1, 0, 1, 0, 1, 0},
           {1, 1, 1, 1, 1, 0}})));
  EXPECT_EQ(partial.pivotColumns, (std::vector<std::size_t>{0, 1, 2, 3, 4, 6}));

  const auto full = Mod2RowEchelon(Random6x9Matrix(), true);
  EXPECT_TRUE(SameMatrix(
      full.echelon,
      MakeMatrix(
          {{1, 0, 0, 0, 0, 0, 0, 0, 0},
           {0, 1, 0, 0, 0, 0, 0, 1, 1},
           {0, 0, 1, 0, 0, 0, 0, 1, 1},
           {0, 0, 0, 1, 0, 0, 0, 0, 0},
           {0, 0, 0, 0, 1, 1, 0, 1, 0},
           {0, 0, 0, 0, 0, 0, 1, 1, 0}})));
  EXPECT_TRUE(SameMatrix(
      full.transform,
      MakeMatrix(
          {{1, 1, 1, 1, 1, 1},
           {0, 1, 1, 0, 1, 1},
           {1, 1, 0, 1, 1, 0},
           {0, 1, 1, 0, 0, 0},
           {0, 1, 0, 1, 0, 0},
           {1, 1, 1, 1, 1, 0}})));
}

////////////////////////////////////////////////////////////
/// @brief The reduced form [I, A] equals the ldpc output; its transforms are also checked for the Hamming matrix.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, ReducedRowEchelonMatchesLdpc) {
  const auto hamming = Mod2ReducedRowEchelon(DocstringHamming());
  EXPECT_EQ(hamming.rank, 3U);
  EXPECT_TRUE(
      SameMatrix(hamming.reduced, MakeMatrix({{1, 0, 0, 1, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 1}, {0, 0, 1, 0, 1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(hamming.rowTransform, MakeMatrix({{0, 0, 1}, {0, 1, 0}, {1, 0, 0}})));
  Mod2Matrix expectedColumns = Mod2Identity(7);
  expectedColumns.row(2).swap(expectedColumns.row(3));
  EXPECT_TRUE(SameMatrix(hamming.columnTransform, expectedColumns));

  const auto random = Mod2ReducedRowEchelon(Random6x9Matrix());
  EXPECT_TRUE(SameMatrix(
      random.reduced,
      MakeMatrix(
          {{1, 0, 0, 0, 0, 0, 0, 0, 0},
           {0, 1, 0, 0, 0, 0, 0, 1, 1},
           {0, 0, 1, 0, 0, 0, 0, 1, 1},
           {0, 0, 0, 1, 0, 0, 0, 0, 0},
           {0, 0, 0, 0, 1, 0, 1, 1, 0},
           {0, 0, 0, 0, 0, 1, 0, 1, 0}})));
}

////////////////////////////////////////////////////////////
/// @brief Kernel bases equal the ldpc output row for row, and an invertible matrix has an empty kernel.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, NullspaceMatchesLdpc) {
  // Docstring example of ldpc.mod2.nullspace.
  EXPECT_TRUE(SameMatrix(
      Mod2Nullspace(DocstringHamming()),
      MakeMatrix({{1, 1, 1, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 0, 0}, {0, 1, 0, 1, 0, 1, 0}, {0, 0, 1, 1, 0, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2Nullspace(RepeatedRowMatrix()), MakeMatrix({{1, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2Nullspace(MakeMatrix({{1, 1, 0}, {0, 1, 1}, {1, 0, 1}})), MakeMatrix({{1, 1, 1}})));
  EXPECT_EQ(Mod2Nullspace(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})).rows(), 0);
  EXPECT_TRUE(SameMatrix(
      Mod2Nullspace(Random6x9Matrix()),
      MakeMatrix({{0, 0, 0, 0, 1, 1, 0, 0, 0}, {0, 1, 1, 0, 1, 0, 1, 1, 0}, {0, 1, 1, 0, 0, 0, 0, 0, 1}})));
}

////////////////////////////////////////////////////////////
/// @brief Pivot rows are the first independent rows from the top, and the row basis consists of those rows.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, PivotRowsAndRowBasisMatchLdpc) {
  EXPECT_EQ(Mod2PivotRows(DocstringHamming()), (std::vector<std::size_t>{0, 1, 2}));
  EXPECT_EQ(Mod2PivotRows(RepeatedRowMatrix()), (std::vector<std::size_t>{0, 2}));
  EXPECT_TRUE(SameMatrix(Mod2RowBasis(RepeatedRowMatrix()), MakeMatrix({{1, 1, 1}, {0, 1, 0}})));
  EXPECT_TRUE(
      SameMatrix(Mod2RowBasis(MakeMatrix({{1, 1, 0}, {0, 1, 1}, {1, 0, 1}})), MakeMatrix({{1, 1, 0}, {0, 1, 1}})));
  EXPECT_EQ(Mod2PivotRows(Random6x9Matrix()), (std::vector<std::size_t>{0, 1, 2, 3, 4, 5}));
}

////////////////////////////////////////////////////////////
/// @brief The unit vectors completing the row space equal the ldpc output; an invertible matrix needs none.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, RowComplementBasisMatchesLdpc) {
  EXPECT_TRUE(SameMatrix(
      Mod2RowComplementBasis(DocstringHamming()),
      MakeMatrix({{1, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(Mod2RowComplementBasis(RepeatedRowMatrix()), MakeMatrix({{1, 0, 0}})));
  EXPECT_TRUE(SameMatrix(
      Mod2RowComplementBasis(Random6x9Matrix()),
      MakeMatrix({{0, 1, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0, 0}})));
  EXPECT_EQ(Mod2RowComplementBasis(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})).rows(), 0);
}

////////////////////////////////////////////////////////////
/// @brief The inverse of a square matrix and the left inverse of a tall one equal the ldpc docstring examples.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, InverseMatchesLdpcDocstrings) {
  const Mod2Matrix square = MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}});
  EXPECT_TRUE(SameMatrix(Mod2Inverse(square), MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2Multiply(Mod2Inverse(square), square), Mod2Identity(3)));

  const Mod2Matrix tall = MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1}});
  EXPECT_TRUE(SameMatrix(Mod2Inverse(tall), MakeMatrix({{1, 1, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}})));
  EXPECT_TRUE(SameMatrix(Mod2Multiply(Mod2Inverse(tall), tall), Mod2Identity(3)));
}

////////////////////////////////////////////////////////////
/// @brief The row span lists all 2^m row combinations in the ldpc order.
////////////////////////////////////////////////////////////
TEST(Mod2ReferenceTest, RowSpanMatchesLdpcOrdering) {
  // gf2dense::row_span ordering: row i of the span sums the input rows at the set bits of i.
  EXPECT_TRUE(SameMatrix(Mod2RowSpan(MakeMatrix({{1, 1, 1}})), MakeMatrix({{0, 0, 0}, {1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(
      Mod2RowSpan(MakeMatrix({{1, 1, 0}, {0, 1, 1}})), MakeMatrix({{0, 0, 0}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}})));
  EXPECT_EQ(Mod2RowSpan(RepCode(3)).rows(), 4);
}

// ---------------------------------------------------------------------------------------------------------------
// Ported from ldpc/python_test/test_mod2.py.
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @brief Repetition and ring codes of length n have rank n - 1, up to length 1000 for a transposed repetition code.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, RankOfRepetitionAndRingCodes) {
  for (Eigen::Index n = 2; n < 10; ++n) {
    EXPECT_EQ(Mod2Rank(RepCode(n)), static_cast<std::size_t>(n - 1));
    EXPECT_EQ(Mod2Rank(RingCode(n)), static_cast<std::size_t>(n - 1));
    EXPECT_EQ(Mod2Rank(RepCode(n).transpose()), static_cast<std::size_t>(n - 1));
  }
  EXPECT_EQ(Mod2Rank(RepCode(1000).transpose()), 999U);
}

////////////////////////////////////////////////////////////
/// @brief Repetition and ring codes have a one-dimensional kernel, and a transposed repetition code has none.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, KernelOfRepetitionAndRingCodes) {
  for (Eigen::Index n = 2; n < 10; ++n) {
    for (const Mod2Matrix& pcm : {RepCode(n), RingCode(n), Mod2Matrix(RingCode(n).transpose())}) {
      const Mod2Matrix kernel = Mod2Kernel(pcm);
      EXPECT_EQ(kernel.rows(), 1);
      EXPECT_EQ(kernel.cols(), n);
      EXPECT_TRUE(IsZero(Mod2Multiply(pcm, kernel.transpose())));
    }
    EXPECT_EQ(Mod2Kernel(RepCode(n).transpose()).rows(), 0);
  }
  EXPECT_EQ(Mod2Kernel(RepCode(1000)).rows(), 1);
  EXPECT_EQ(Mod2Kernel(RepCode(1000)).cols(), 1000);
  for (Eigen::Index n = 3; n < 100; ++n) {
    EXPECT_TRUE(IsZero(Mod2Multiply(RepCode(n), Mod2Kernel(RepCode(n)).transpose())));
  }
}

////////////////////////////////////////////////////////////
/// @brief Hamming codes with r checks have a kernel of dimension 2^r - 1 - r that the check matrix annihilates.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, KernelOfHammingCodes) {
  for (int r = 3; r < 12; ++r) {
    const Mod2Matrix pcm = HammingCode(r);
    const Mod2Matrix kernel = Mod2Kernel(pcm);
    EXPECT_EQ(kernel.rows(), (Eigen::Index{1} << r) - 1 - r);
    EXPECT_EQ(kernel.cols(), (Eigen::Index{1} << r) - 1);
    EXPECT_TRUE(IsZero(Mod2Multiply(pcm, kernel.transpose())));
  }
}

////////////////////////////////////////////////////////////
/// @brief P * L * U equals the original repetition, ring or Hamming check matrix.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, PluDecompositionReproducesMatrix) {
  for (Eigen::Index d = 2; d < 10; ++d) {
    for (const Mod2Matrix& pcm : {RepCode(d), RingCode(d), HammingCode(static_cast<int>(d))}) {
      const Mod2PluDecomposition plu(pcm);
      EXPECT_TRUE(SameMatrix(Mod2Multiply(Mod2Multiply(plu.P(), plu.L()), plu.U()), pcm));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief LuSolve returns a solution of A x = y for every y drawn from the image of A.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, LuSolveSolvesConsistentSystems) {
  std::mt19937_64 engine(11);
  for (Eigen::Index d = 2; d < 10; ++d) {
    for (const Mod2Matrix& pcm : {RepCode(d), RingCode(d), HammingCode(static_cast<int>(d))}) {
      const Mod2PluDecomposition plu(pcm);
      const Mod2Vector y = Mod2Multiply(pcm, RandomVector(pcm.cols(), engine));
      EXPECT_TRUE(SameMatrix(Mod2Multiply(pcm, plu.LuSolve(y)), y));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every row of the identity is a pivot row, and leading zero rows are skipped.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, PivotRows) {
  EXPECT_EQ(Mod2PivotRows(Mod2Identity(3)), (std::vector<std::size_t>{0, 1, 2}));
  const Mod2Matrix padded = Mod2VStack(Mod2Matrix::Zero(3, 7), HammingCode(3));
  EXPECT_EQ(Mod2PivotRows(padded), (std::vector<std::size_t>{3, 4, 5}));
}

////////////////////////////////////////////////////////////
/// @brief Rank of an invertible 4x4 matrix, and rank and kernel of a full-row-rank 2x5 matrix.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcPythonTest, RankCases) {
  EXPECT_EQ(Mod2Rank(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})), 4U);
  const Mod2Matrix wide = MakeMatrix({{1, 0, 1, 0, 1}, {0, 1, 0, 1, 1}});
  EXPECT_EQ(Mod2Rank(wide), 2U);
  const Mod2Matrix kernel = Mod2Kernel(wide);
  EXPECT_EQ(kernel.rows(), 3);
  EXPECT_TRUE(IsZero(Mod2Multiply(kernel, wide.transpose())));
}

// ---------------------------------------------------------------------------------------------------------------
// Ported from ldpc/cpp_test (TestGf2Dense, TestGf2Linalg, TestGf2DenseApplications).
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @brief Zero rows and a repeated copy of a Hamming matrix leave its rank and pivot counts unchanged.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, RankAndPivotRowsOfStackedHammingCodes) {
  for (int r = 3; r < 10; ++r) {
    const Mod2Matrix hamming = HammingCode(r);
    const Mod2Matrix stacked =
        Mod2VStack(Mod2VStack(Mod2Matrix::Zero(hamming.rows(), hamming.cols()), hamming), hamming);
    EXPECT_EQ(Mod2Rank(stacked), static_cast<std::size_t>(r));
    EXPECT_EQ(Mod2PivotRows(stacked).size(), static_cast<std::size_t>(r));
    EXPECT_EQ(Mod2PluDecomposition(stacked).Pivots().size(), static_cast<std::size_t>(r));
  }
}

////////////////////////////////////////////////////////////
/// @brief Zero rows above a ring code do not change its rank.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, RankOfPaddedRingCode) {
  EXPECT_EQ(Mod2Rank(Mod2VStack(Mod2Matrix::Zero(3, 3), RingCode(3))), 2U);
}

////////////////////////////////////////////////////////////
/// @brief Clearing one diagonal entry of the identity makes that unit vector the row complement.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, RowComplementOfIdentityWithMissingEntry) {
  for (Eigen::Index i = 0; i < 5; ++i) {
    Mod2Matrix pcm = Mod2Identity(5);
    pcm(i, i) = 0;
    Mod2Matrix expected = Mod2Matrix::Zero(1, 5);
    expected(0, i) = 1;
    EXPECT_TRUE(SameMatrix(Mod2RowComplementBasis(pcm), expected));
  }
  EXPECT_EQ(Mod2RowComplementBasis(Mod2Matrix::Ones(1, 4)).rows(), 3);
}

////////////////////////////////////////////////////////////
/// @brief The PLU decomposition of the Hamming matrix reports its rank and pivot columns.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, PluPivotsOnHammingCode) {
  const Mod2PluDecomposition plu(DocstringHamming());
  EXPECT_EQ(plu.Rank(), 3U);
  EXPECT_EQ(plu.Pivots(), (std::vector<std::size_t>{0, 1, 3}));
}

////////////////////////////////////////////////////////////
/// @brief PLU reproduces and solves rank-deficient matrices padded with zero columns or zero rows.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, LuSolveOnPaddedMatrices) {
  std::mt19937_64 engine(5);
  const Mod2Matrix ring = RingCode(7);
  const Mod2Matrix leftPadded = Mod2HStack(Mod2Matrix::Zero(7, 3), ring);
  const Mod2Matrix topPadded = Mod2VStack(Mod2Matrix::Zero(3, 7), ring);
  for (const Mod2Matrix& pcm : {leftPadded, topPadded}) {
    const Mod2PluDecomposition plu(pcm);
    EXPECT_EQ(plu.Rank(), 6U);
    EXPECT_TRUE(SameMatrix(Mod2Multiply(Mod2Multiply(plu.P(), plu.L()), plu.U()), pcm));
    for (int trial = 0; trial < 20; ++trial) {
      const Mod2Vector y = Mod2Multiply(pcm, RandomVector(pcm.cols(), engine));
      EXPECT_TRUE(SameMatrix(Mod2Multiply(pcm, plu.LuSolve(y)), y));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact distances of Hamming and repetition codes; a code with no nonzero codeword returns -1.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, ExactCodeDistance) {
  EXPECT_EQ(Mod2ComputeExactCodeDistance(HammingCode(3)), 3);
  EXPECT_EQ(Mod2ComputeExactCodeDistance(Mod2Identity(3)), -1);
  EXPECT_EQ(Mod2ComputeExactCodeDistance(RepCode(6)), 6);
  EXPECT_EQ(Mod2ComputeExactCodeDistance(HammingCode(4)), 3);
}

////////////////////////////////////////////////////////////
/// @brief The seeded search finds distance 3 for a Hamming code and saves valid codewords; an empty kernel returns -1.
////////////////////////////////////////////////////////////
TEST(Mod2LdpcCppTest, EstimateCodeDistance) {
  const auto estimate = Mod2EstimateCodeDistance(HammingCode(7), 0.025, 10, 42);
  EXPECT_EQ(estimate.minDistance, 3);
  EXPECT_GE(estimate.samplesSearched, 1U);
  EXPECT_LE(estimate.minWeightWords.rows(), 10);
  ASSERT_GE(estimate.minWeightWords.rows(), 1);
  EXPECT_EQ(estimate.minWeightWords.row(0).cast<int>().sum(), 3);
  for (Eigen::Index row = 0; row < estimate.minWeightWords.rows(); ++row) {
    const Mod2Vector word = estimate.minWeightWords.row(row).transpose();
    EXPECT_TRUE(IsZero(Mod2Multiply(HammingCode(7), word)));
  }

  const auto trivial = Mod2EstimateCodeDistance(Mod2Identity(4), 0.0);
  EXPECT_EQ(trivial.minDistance, -1);
  EXPECT_EQ(trivial.samplesSearched, 0U);
}

// ---------------------------------------------------------------------------------------------------------------
// Algebraic identities on random matrices.
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @class Mod2PropertyTest
/// @brief Random matrices across shapes and densities, including rank-deficient and all-zero ones.
////////////////////////////////////////////////////////////
class Mod2PropertyTest : public ::testing::TestWithParam<std::tuple<Eigen::Index, Eigen::Index, double>> {};

////////////////////////////////////////////////////////////
/// @brief Echelon transforms, rank-nullity, row basis and complement, and PLU solves satisfy their defining identities.
////////////////////////////////////////////////////////////
TEST_P(Mod2PropertyTest, IdentitiesHold) {
  const auto [rows, columns, density] = GetParam();
  std::mt19937_64 engine(static_cast<std::uint64_t>(rows * 1000 + columns) ^ static_cast<std::uint64_t>(density * 97));
  for (int trial = 0; trial < 10; ++trial) {
    const Mod2Matrix matrix = RandomMatrix(rows, columns, density, engine);
    const std::size_t rank = Mod2Rank(matrix);

    // Row echelon transform and rank of the transpose.
    for (const bool full : {false, true}) {
      const auto echelon = Mod2RowEchelon(matrix, full);
      EXPECT_TRUE(SameMatrix(Mod2Multiply(echelon.transform, matrix), echelon.echelon));
      EXPECT_EQ(Mod2Rank(echelon.transform), static_cast<std::size_t>(rows));
    }
    EXPECT_EQ(Mod2Rank(Mod2Matrix(matrix.transpose())), rank);

    // Rank-nullity, and the kernel is an independent set annihilated by the matrix.
    const Mod2Matrix kernel = Mod2Nullspace(matrix);
    EXPECT_EQ(rank + static_cast<std::size_t>(kernel.rows()), static_cast<std::size_t>(columns));
    if (kernel.rows() > 0 && rows > 0) {
      EXPECT_TRUE(IsZero(Mod2Multiply(matrix, kernel.transpose())));
    }
    EXPECT_EQ(Mod2Rank(kernel), static_cast<std::size_t>(kernel.rows()));

    // The reduced form is R * M * Q = [I A; 0 0] and is a fixed point of reduction.
    const auto reduced = Mod2ReducedRowEchelon(matrix);
    EXPECT_EQ(reduced.rank, rank);
    EXPECT_TRUE(
        SameMatrix(Mod2Multiply(Mod2Multiply(reduced.rowTransform, matrix), reduced.columnTransform), reduced.reduced));
    EXPECT_TRUE(SameMatrix(reduced.reduced.topLeftCorner(rank, rank), Mod2Identity(rank)));
    EXPECT_TRUE(IsZero(reduced.reduced.bottomRows(rows - static_cast<Eigen::Index>(rank))));
    EXPECT_TRUE(SameMatrix(Mod2ReducedRowEchelon(reduced.reduced).reduced, reduced.reduced));

    // A row basis plus its complement spans the whole space.
    const Mod2Matrix basis = Mod2RowBasis(matrix);
    const Mod2Matrix complement = Mod2RowComplementBasis(matrix);
    EXPECT_EQ(static_cast<std::size_t>(basis.rows()), rank);
    EXPECT_EQ(Mod2Rank(Mod2VStack(basis, complement)), static_cast<std::size_t>(columns));
    EXPECT_EQ(basis.rows() + complement.rows(), columns);

    // PLU reproduces the matrix, solves consistent systems and rejects inconsistent ones.
    const Mod2PluDecomposition plu(matrix);
    EXPECT_EQ(plu.Rank(), rank);
    EXPECT_TRUE(SameMatrix(Mod2Multiply(Mod2Multiply(plu.P(), plu.L()), plu.U()), matrix));
    const Mod2Vector y = Mod2Multiply(matrix, RandomVector(columns, engine));
    EXPECT_TRUE(plu.InImage(y));
    EXPECT_TRUE(SameMatrix(Mod2Multiply(matrix, plu.LuSolve(y)), y));
    if (rank < static_cast<std::size_t>(rows)) {
      // A vector orthogonal to the image cannot be in it once it has a nonzero inner product with itself.
      const Mod2Matrix leftKernel = Mod2Nullspace(Mod2Matrix(matrix.transpose()));
      for (Eigen::Index row = 0; row < leftKernel.rows(); ++row) {
        const Mod2Vector candidate = leftKernel.row(row).transpose();
        if (candidate.cast<int>().sum() % 2 == 1) {
          EXPECT_FALSE(plu.InImage(candidate));
          EXPECT_THROW(plu.LuSolve(candidate), std::invalid_argument);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Registers square, wide, tall, sparse and all-zero matrix shapes for the property tests.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    Shapes,
    Mod2PropertyTest,
    ::testing::Values(
        std::make_tuple(Eigen::Index{1}, Eigen::Index{1}, 0.5),
        std::make_tuple(Eigen::Index{5}, Eigen::Index{5}, 0.5),
        std::make_tuple(Eigen::Index{8}, Eigen::Index{20}, 0.3),
        std::make_tuple(Eigen::Index{20}, Eigen::Index{8}, 0.3),
        std::make_tuple(Eigen::Index{30}, Eigen::Index{30}, 0.1),
        std::make_tuple(Eigen::Index{40}, Eigen::Index{72}, 0.05),
        std::make_tuple(Eigen::Index{12}, Eigen::Index{12}, 0.0)));

////////////////////////////////////////////////////////////
/// @brief The inverse of a random invertible matrix works from both sides, and a singular matrix is rejected.
////////////////////////////////////////////////////////////
TEST(Mod2PropertyInverseTest, InverseOfRandomInvertibleMatrices) {
  std::mt19937_64 engine(3);
  int checked = 0;
  while (checked < 20) {
    const Mod2Matrix matrix = RandomMatrix(16, 16, 0.5, engine);
    if (Mod2Rank(matrix) != 16U) {
      EXPECT_THROW(Mod2Inverse(matrix), std::invalid_argument);
      continue;
    }
    const Mod2Matrix inverse = Mod2Inverse(matrix);
    EXPECT_TRUE(SameMatrix(Mod2Multiply(inverse, matrix), Mod2Identity(16)));
    EXPECT_TRUE(SameMatrix(Mod2Multiply(matrix, inverse), Mod2Identity(16)));
    ++checked;
  }
}

////////////////////////////////////////////////////////////
/// @brief The estimated distance is never below the exact distance.
////////////////////////////////////////////////////////////
TEST(Mod2PropertyInverseTest, DistanceEstimateNeverBeatsExactDistance) {
  std::mt19937_64 engine(9);
  for (int trial = 0; trial < 10; ++trial) {
    const Mod2Matrix pcm = RandomMatrix(6, 14, 0.4, engine);
    const int exact = Mod2ComputeExactCodeDistance(pcm);
    const auto estimate = Mod2EstimateCodeDistance(pcm, 0.0, 5, static_cast<std::uint64_t>(trial));
    EXPECT_GE(estimate.minDistance, exact);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Helpers and input validation.
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @brief Row-adjacency conversion round-trips, cancels repeated columns and rejects invalid indices and row counts.
////////////////////////////////////////////////////////////
TEST(Mod2HelperTest, RowAdjacencyRoundTrip) {
  const Mod2Matrix matrix = Random6x9Matrix();
  const Mod2RowAdjacency adjacency = Mod2ToRowAdjacency(matrix);
  EXPECT_EQ(adjacency[1], (std::vector<std::size_t>{2, 3, 6, 8}));
  EXPECT_TRUE(SameMatrix(Mod2FromRowAdjacency(6, 9, adjacency), matrix));
  EXPECT_TRUE(SameMatrix(Mod2FromRowAdjacency(1, 3, {{0, 0, 2}}), MakeMatrix({{0, 0, 1}})));
  EXPECT_THROW(Mod2FromRowAdjacency(1, 3, {{3}}), std::out_of_range);
  EXPECT_THROW(Mod2FromRowAdjacency(2, 3, {{0}}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Stacking, multiplication and row addition give the expected matrices, and mismatched shapes are rejected.
////////////////////////////////////////////////////////////
TEST(Mod2HelperTest, StackingAndMultiplication) {
  const Mod2Matrix a = MakeMatrix({{1, 0}, {1, 1}});
  EXPECT_TRUE(SameMatrix(Mod2HStack(a, Mod2Identity(2)), MakeMatrix({{1, 0, 1, 0}, {1, 1, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2VStack(a, Mod2Identity(2)), MakeMatrix({{1, 0}, {1, 1}, {1, 0}, {0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2Multiply(a, a), MakeMatrix({{1, 0}, {0, 1}})));
  Mod2Matrix rows = a;
  Mod2AddRowInto(rows, 0, 1);
  EXPECT_TRUE(SameMatrix(rows, MakeMatrix({{1, 0}, {0, 1}})));
  EXPECT_THROW(Mod2Multiply(a, Mod2Identity(3)), std::invalid_argument);
  EXPECT_THROW(Mod2HStack(a, Mod2Identity(3)), std::invalid_argument);
  EXPECT_THROW(Mod2VStack(a, Mod2Identity(3)), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Matrix and vector entries other than 0 and 1 are rejected, as is a right-hand side of the wrong length.
////////////////////////////////////////////////////////////
TEST(Mod2HelperTest, RejectsNonBinaryInput) {
  Mod2Matrix bad = Mod2Identity(3);
  bad(1, 2) = 2;
  EXPECT_THROW(Mod2Rank(bad), std::invalid_argument);
  EXPECT_THROW(Mod2Nullspace(bad), std::invalid_argument);
  EXPECT_THROW(Mod2PluDecomposition{bad}, std::invalid_argument);
  const Mod2PluDecomposition plu(Mod2Identity(3));
  Mod2Vector y = Mod2Vector::Zero(3);
  y(0) = 2;
  EXPECT_THROW(plu.LuSolve(y), std::invalid_argument);
  EXPECT_THROW(plu.LuSolve(Mod2Vector::Zero(2)), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief An oversized row span, the inverse of a wide matrix and a negative search time are rejected.
////////////////////////////////////////////////////////////
TEST(Mod2HelperTest, RejectsUnsupportedSizes) {
  EXPECT_THROW(Mod2RowSpan(Mod2Matrix::Zero(21, 2)), std::length_error);
  EXPECT_THROW(Mod2Inverse(MakeMatrix({{1, 1, 0}, {0, 1, 1}})), std::invalid_argument);
  EXPECT_THROW(Mod2EstimateCodeDistance(HammingCode(3), -1.0), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Matrices with no rows or no columns are accepted and give the expected rank, kernel and row complement.
////////////////////////////////////////////////////////////
TEST(Mod2HelperTest, HandlesEmptyMatrices) {
  EXPECT_EQ(Mod2Rank(Mod2Matrix(0, 4)), 0U);
  EXPECT_TRUE(SameMatrix(Mod2Nullspace(Mod2Matrix(0, 4)), Mod2Identity(4)));
  EXPECT_EQ(Mod2Nullspace(Mod2Matrix(3, 0)).rows(), 0);
  EXPECT_TRUE(SameMatrix(Mod2RowComplementBasis(Mod2Matrix(0, 3)), Mod2Identity(3)));
}
