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

namespace {

  ////////////////////////////////////////////////////////////
  /// @brief Builds a binary matrix from nested row literals.
  ///
  /// @param rows Row values, each 0 or 1.
  /// @param columns Column count, used when @p rows is empty.
  /// @return Matrix with the given entries.
  ////////////////////////////////////////////////////////////
  Mod2::Matrix MakeMatrix(std::initializer_list<std::initializer_list<int>> rows, Eigen::Index columns = -1) {
    const Eigen::Index columnCount = (rows.size() == 0) ? columns : static_cast<Eigen::Index>(rows.begin()->size());
    Mod2::Matrix matrix(static_cast<Eigen::Index>(rows.size()), columnCount);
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
  Mod2::Matrix RepCode(const Eigen::Index n) {
    Mod2::Matrix matrix = Mod2::Matrix::Zero(n - 1, n);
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
  Mod2::Matrix RingCode(const Eigen::Index n) {
    Mod2::Matrix matrix = Mod2::Matrix::Zero(n, n);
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
  Mod2::Matrix HammingCode(const int r) {
    const Eigen::Index n = (Eigen::Index{1} << r) - 1;
    Mod2::Matrix matrix = Mod2::Matrix::Zero(r, n);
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
  Mod2::Matrix RandomMatrix(
      const Eigen::Index rows,
      const Eigen::Index columns,
      const double density,
      std::mt19937_64& engine) {
    std::bernoulli_distribution one(density);
    Mod2::Matrix matrix(rows, columns);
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
  Mod2::Vector RandomVector(const Eigen::Index length, std::mt19937_64& engine) {
    std::bernoulli_distribution one(0.5);
    Mod2::Vector vector(length);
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
  Mod2::Matrix DocstringHamming() {
    return MakeMatrix({{0, 0, 0, 1, 1, 1, 1}, {0, 1, 1, 0, 0, 1, 1}, {1, 0, 1, 0, 1, 0, 1}});
  }

  ////////////////////////////////////////////////////////////
  /// @brief Rank-deficient matrix with a repeated row.
  ///
  /// @return 3 x 3 matrix of rank 2.
  ////////////////////////////////////////////////////////////
  Mod2::Matrix RepeatedRowMatrix() {
    return MakeMatrix({{1, 1, 1}, {1, 1, 1}, {0, 1, 0}});
  }

  ////////////////////////////////////////////////////////////
  /// @brief Full-row-rank 6 x 9 matrix drawn by numpy's default_rng(7) when the references were generated.
  ///
  /// @return Fixed 6 x 9 matrix.
  ////////////////////////////////////////////////////////////
  Mod2::Matrix Random6x9Matrix() {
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
  ::testing::AssertionResult SameMatrix(const ActualType& actual, const ExpectedType& expected) {
    const Mod2::Matrix left = actual;
    const Mod2::Matrix right = expected;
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
  bool IsZero(const Mod2::Matrix& matrix) {
    return (matrix.array() == 0).all();
  }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Exact outputs of the Python ldpc 2.4.1 mod2 module on fixed matrices.
// ---------------------------------------------------------------------------------------------------------------

TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnHammingCode) {
  const auto result = Mod2::RowEchelon(DocstringHamming());
  EXPECT_EQ(result.rank, 3U);
  EXPECT_TRUE(
      SameMatrix(result.echelon, MakeMatrix({{1, 0, 1, 0, 1, 0, 1}, {0, 1, 1, 0, 0, 1, 1}, {0, 0, 0, 1, 1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(result.transform, MakeMatrix({{0, 0, 1}, {0, 1, 0}, {1, 0, 0}})));
  EXPECT_EQ(result.pivotColumns, (std::vector<std::size_t>{0, 1, 3}));
}

TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnRepeatedRows) {
  const auto partial = Mod2::RowEchelon(RepeatedRowMatrix());
  EXPECT_EQ(partial.rank, 2U);
  EXPECT_TRUE(SameMatrix(partial.echelon, MakeMatrix({{1, 1, 1}, {0, 1, 0}, {0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(partial.transform, MakeMatrix({{1, 0, 0}, {0, 0, 1}, {1, 1, 0}})));
  EXPECT_EQ(partial.pivotColumns, (std::vector<std::size_t>{0, 1}));

  const auto full = Mod2::RowEchelon(RepeatedRowMatrix(), true);
  EXPECT_TRUE(SameMatrix(full.echelon, MakeMatrix({{1, 0, 1}, {0, 1, 0}, {0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(full.transform, MakeMatrix({{1, 0, 1}, {0, 0, 1}, {1, 1, 0}})));
}

TEST(Mod2ReferenceTest, RowEchelonMatchesLdpcOnRandomMatrix) {
  const auto partial = Mod2::RowEchelon(Random6x9Matrix());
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

  const auto full = Mod2::RowEchelon(Random6x9Matrix(), true);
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

TEST(Mod2ReferenceTest, ReducedRowEchelonMatchesLdpc) {
  const auto hamming = Mod2::ReducedRowEchelon(DocstringHamming());
  EXPECT_EQ(hamming.rank, 3U);
  EXPECT_TRUE(
      SameMatrix(hamming.reduced, MakeMatrix({{1, 0, 0, 1, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 1}, {0, 0, 1, 0, 1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(hamming.rowTransform, MakeMatrix({{0, 0, 1}, {0, 1, 0}, {1, 0, 0}})));
  Mod2::Matrix expectedColumns = Mod2::Identity(7);
  expectedColumns.row(2).swap(expectedColumns.row(3));
  EXPECT_TRUE(SameMatrix(hamming.columnTransform, expectedColumns));

  const auto random = Mod2::ReducedRowEchelon(Random6x9Matrix());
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

TEST(Mod2ReferenceTest, NullspaceMatchesLdpc) {
  // Docstring example of ldpc.mod2.nullspace.
  EXPECT_TRUE(SameMatrix(
      Mod2::Nullspace(DocstringHamming()),
      MakeMatrix({{1, 1, 1, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 0, 0}, {0, 1, 0, 1, 0, 1, 0}, {0, 0, 1, 1, 0, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2::Nullspace(RepeatedRowMatrix()), MakeMatrix({{1, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2::Nullspace(MakeMatrix({{1, 1, 0}, {0, 1, 1}, {1, 0, 1}})), MakeMatrix({{1, 1, 1}})));
  EXPECT_EQ(Mod2::Nullspace(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})).rows(), 0);
  EXPECT_TRUE(SameMatrix(
      Mod2::Nullspace(Random6x9Matrix()),
      MakeMatrix({{0, 0, 0, 0, 1, 1, 0, 0, 0}, {0, 1, 1, 0, 1, 0, 1, 1, 0}, {0, 1, 1, 0, 0, 0, 0, 0, 1}})));
}

TEST(Mod2ReferenceTest, PivotRowsAndRowBasisMatchLdpc) {
  EXPECT_EQ(Mod2::PivotRows(DocstringHamming()), (std::vector<std::size_t>{0, 1, 2}));
  EXPECT_EQ(Mod2::PivotRows(RepeatedRowMatrix()), (std::vector<std::size_t>{0, 2}));
  EXPECT_TRUE(SameMatrix(Mod2::RowBasis(RepeatedRowMatrix()), MakeMatrix({{1, 1, 1}, {0, 1, 0}})));
  EXPECT_TRUE(
      SameMatrix(Mod2::RowBasis(MakeMatrix({{1, 1, 0}, {0, 1, 1}, {1, 0, 1}})), MakeMatrix({{1, 1, 0}, {0, 1, 1}})));
  EXPECT_EQ(Mod2::PivotRows(Random6x9Matrix()), (std::vector<std::size_t>{0, 1, 2, 3, 4, 5}));
}

TEST(Mod2ReferenceTest, RowComplementBasisMatchesLdpc) {
  EXPECT_TRUE(SameMatrix(
      Mod2::RowComplementBasis(DocstringHamming()),
      MakeMatrix({{1, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0}})));
  EXPECT_TRUE(SameMatrix(Mod2::RowComplementBasis(RepeatedRowMatrix()), MakeMatrix({{1, 0, 0}})));
  EXPECT_TRUE(SameMatrix(
      Mod2::RowComplementBasis(Random6x9Matrix()),
      MakeMatrix({{0, 1, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0, 0}})));
  EXPECT_EQ(Mod2::RowComplementBasis(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})).rows(), 0);
}

TEST(Mod2ReferenceTest, InverseMatchesLdpcDocstrings) {
  const Mod2::Matrix square = MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}});
  EXPECT_TRUE(SameMatrix(Mod2::Inverse(square), MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2::Multiply(Mod2::Inverse(square), square), Mod2::Identity(3)));

  const Mod2::Matrix tall = MakeMatrix({{1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1}});
  EXPECT_TRUE(SameMatrix(Mod2::Inverse(tall), MakeMatrix({{1, 1, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}})));
  EXPECT_TRUE(SameMatrix(Mod2::Multiply(Mod2::Inverse(tall), tall), Mod2::Identity(3)));
}

TEST(Mod2ReferenceTest, RowSpanMatchesLdpcOrdering) {
  // gf2dense::row_span ordering: row i of the span sums the input rows at the set bits of i.
  EXPECT_TRUE(SameMatrix(Mod2::RowSpan(MakeMatrix({{1, 1, 1}})), MakeMatrix({{0, 0, 0}, {1, 1, 1}})));
  EXPECT_TRUE(SameMatrix(
      Mod2::RowSpan(MakeMatrix({{1, 1, 0}, {0, 1, 1}})), MakeMatrix({{0, 0, 0}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}})));
  EXPECT_EQ(Mod2::RowSpan(RepCode(3)).rows(), 4);
}

// ---------------------------------------------------------------------------------------------------------------
// Ported from ldpc/python_test/test_mod2.py.
// ---------------------------------------------------------------------------------------------------------------

TEST(Mod2LdpcPythonTest, RankOfRepetitionAndRingCodes) {
  for (Eigen::Index n = 2; n < 10; ++n) {
    EXPECT_EQ(Mod2::Rank(RepCode(n)), static_cast<std::size_t>(n - 1));
    EXPECT_EQ(Mod2::Rank(RingCode(n)), static_cast<std::size_t>(n - 1));
    EXPECT_EQ(Mod2::Rank(RepCode(n).transpose()), static_cast<std::size_t>(n - 1));
  }
  EXPECT_EQ(Mod2::Rank(RepCode(1000).transpose()), 999U);
}

TEST(Mod2LdpcPythonTest, KernelOfRepetitionAndRingCodes) {
  for (Eigen::Index n = 2; n < 10; ++n) {
    for (const Mod2::Matrix& pcm : {RepCode(n), RingCode(n), Mod2::Matrix(RingCode(n).transpose())}) {
      const Mod2::Matrix kernel = Mod2::Kernel(pcm);
      EXPECT_EQ(kernel.rows(), 1);
      EXPECT_EQ(kernel.cols(), n);
      EXPECT_TRUE(IsZero(Mod2::Multiply(pcm, kernel.transpose())));
    }
    EXPECT_EQ(Mod2::Kernel(RepCode(n).transpose()).rows(), 0);
  }
  EXPECT_EQ(Mod2::Kernel(RepCode(1000)).rows(), 1);
  EXPECT_EQ(Mod2::Kernel(RepCode(1000)).cols(), 1000);
  for (Eigen::Index n = 3; n < 100; ++n) {
    EXPECT_TRUE(IsZero(Mod2::Multiply(RepCode(n), Mod2::Kernel(RepCode(n)).transpose())));
  }
}

TEST(Mod2LdpcPythonTest, KernelOfHammingCodes) {
  for (int r = 3; r < 12; ++r) {
    const Mod2::Matrix pcm = HammingCode(r);
    const Mod2::Matrix kernel = Mod2::Kernel(pcm);
    EXPECT_EQ(kernel.rows(), (Eigen::Index{1} << r) - 1 - r);
    EXPECT_EQ(kernel.cols(), (Eigen::Index{1} << r) - 1);
    EXPECT_TRUE(IsZero(Mod2::Multiply(pcm, kernel.transpose())));
  }
}

TEST(Mod2LdpcPythonTest, PluDecompositionReproducesMatrix) {
  for (Eigen::Index d = 2; d < 10; ++d) {
    for (const Mod2::Matrix& pcm : {RepCode(d), RingCode(d), HammingCode(static_cast<int>(d))}) {
      const Mod2::PluDecomposition plu(pcm);
      EXPECT_TRUE(SameMatrix(Mod2::Multiply(Mod2::Multiply(plu.P(), plu.L()), plu.U()), pcm));
    }
  }
}

TEST(Mod2LdpcPythonTest, LuSolveSolvesConsistentSystems) {
  std::mt19937_64 engine(11);
  for (Eigen::Index d = 2; d < 10; ++d) {
    for (const Mod2::Matrix& pcm : {RepCode(d), RingCode(d), HammingCode(static_cast<int>(d))}) {
      const Mod2::PluDecomposition plu(pcm);
      const Mod2::Vector y = Mod2::Multiply(pcm, RandomVector(pcm.cols(), engine));
      EXPECT_TRUE(SameMatrix(Mod2::Multiply(pcm, plu.LuSolve(y)), y));
    }
  }
}

TEST(Mod2LdpcPythonTest, PivotRows) {
  EXPECT_EQ(Mod2::PivotRows(Mod2::Identity(3)), (std::vector<std::size_t>{0, 1, 2}));
  const Mod2::Matrix padded = Mod2::VStack(Mod2::Matrix::Zero(3, 7), HammingCode(3));
  EXPECT_EQ(Mod2::PivotRows(padded), (std::vector<std::size_t>{3, 4, 5}));
}

TEST(Mod2LdpcPythonTest, RankCases) {
  EXPECT_EQ(Mod2::Rank(MakeMatrix({{0, 0, 1, 0}, {0, 0, 1, 1}, {1, 1, 0, 0}, {0, 1, 0, 0}})), 4U);
  const Mod2::Matrix wide = MakeMatrix({{1, 0, 1, 0, 1}, {0, 1, 0, 1, 1}});
  EXPECT_EQ(Mod2::Rank(wide), 2U);
  const Mod2::Matrix kernel = Mod2::Kernel(wide);
  EXPECT_EQ(kernel.rows(), 3);
  EXPECT_TRUE(IsZero(Mod2::Multiply(kernel, wide.transpose())));
}

// ---------------------------------------------------------------------------------------------------------------
// Ported from ldpc/cpp_test (TestGf2Dense, TestGf2Linalg, TestGf2DenseApplications).
// ---------------------------------------------------------------------------------------------------------------

TEST(Mod2LdpcCppTest, RankAndPivotRowsOfStackedHammingCodes) {
  for (int r = 3; r < 10; ++r) {
    const Mod2::Matrix hamming = HammingCode(r);
    const Mod2::Matrix stacked =
        Mod2::VStack(Mod2::VStack(Mod2::Matrix::Zero(hamming.rows(), hamming.cols()), hamming), hamming);
    EXPECT_EQ(Mod2::Rank(stacked), static_cast<std::size_t>(r));
    EXPECT_EQ(Mod2::PivotRows(stacked).size(), static_cast<std::size_t>(r));
    EXPECT_EQ(Mod2::PluDecomposition(stacked).Pivots().size(), static_cast<std::size_t>(r));
  }
}

TEST(Mod2LdpcCppTest, RankOfPaddedRingCode) {
  EXPECT_EQ(Mod2::Rank(Mod2::VStack(Mod2::Matrix::Zero(3, 3), RingCode(3))), 2U);
}

TEST(Mod2LdpcCppTest, RowComplementOfIdentityWithMissingEntry) {
  for (Eigen::Index i = 0; i < 5; ++i) {
    Mod2::Matrix pcm = Mod2::Identity(5);
    pcm(i, i) = 0;
    Mod2::Matrix expected = Mod2::Matrix::Zero(1, 5);
    expected(0, i) = 1;
    EXPECT_TRUE(SameMatrix(Mod2::RowComplementBasis(pcm), expected));
  }
  EXPECT_EQ(Mod2::RowComplementBasis(Mod2::Matrix::Ones(1, 4)).rows(), 3);
}

TEST(Mod2LdpcCppTest, PluPivotsOnHammingCode) {
  const Mod2::PluDecomposition plu(DocstringHamming());
  EXPECT_EQ(plu.Rank(), 3U);
  EXPECT_EQ(plu.Pivots(), (std::vector<std::size_t>{0, 1, 3}));
}

TEST(Mod2LdpcCppTest, LuSolveOnPaddedMatrices) {
  std::mt19937_64 engine(5);
  const Mod2::Matrix ring = RingCode(7);
  const Mod2::Matrix leftPadded = Mod2::HStack(Mod2::Matrix::Zero(7, 3), ring);
  const Mod2::Matrix topPadded = Mod2::VStack(Mod2::Matrix::Zero(3, 7), ring);
  for (const Mod2::Matrix& pcm : {leftPadded, topPadded}) {
    const Mod2::PluDecomposition plu(pcm);
    EXPECT_EQ(plu.Rank(), 6U);
    EXPECT_TRUE(SameMatrix(Mod2::Multiply(Mod2::Multiply(plu.P(), plu.L()), plu.U()), pcm));
    for (int trial = 0; trial < 20; ++trial) {
      const Mod2::Vector y = Mod2::Multiply(pcm, RandomVector(pcm.cols(), engine));
      EXPECT_TRUE(SameMatrix(Mod2::Multiply(pcm, plu.LuSolve(y)), y));
    }
  }
}

TEST(Mod2LdpcCppTest, ExactCodeDistance) {
  EXPECT_EQ(Mod2::ComputeExactCodeDistance(HammingCode(3)), 3);
  EXPECT_EQ(Mod2::ComputeExactCodeDistance(Mod2::Identity(3)), -1);
  EXPECT_EQ(Mod2::ComputeExactCodeDistance(RepCode(6)), 6);
  EXPECT_EQ(Mod2::ComputeExactCodeDistance(HammingCode(4)), 3);
}

TEST(Mod2LdpcCppTest, EstimateCodeDistance) {
  const auto estimate = Mod2::EstimateCodeDistance(HammingCode(7), 0.025, 10, 42);
  EXPECT_EQ(estimate.minDistance, 3);
  EXPECT_GE(estimate.samplesSearched, 1U);
  EXPECT_LE(estimate.minWeightWords.rows(), 10);
  ASSERT_GE(estimate.minWeightWords.rows(), 1);
  EXPECT_EQ(estimate.minWeightWords.row(0).cast<int>().sum(), 3);
  for (Eigen::Index row = 0; row < estimate.minWeightWords.rows(); ++row) {
    const Mod2::Vector word = estimate.minWeightWords.row(row).transpose();
    EXPECT_TRUE(IsZero(Mod2::Multiply(HammingCode(7), word)));
  }

  const auto trivial = Mod2::EstimateCodeDistance(Mod2::Identity(4), 0.0);
  EXPECT_EQ(trivial.minDistance, -1);
  EXPECT_EQ(trivial.samplesSearched, 0U);
}

// ---------------------------------------------------------------------------------------------------------------
// Algebraic identities on random matrices.
// ---------------------------------------------------------------------------------------------------------------

////////////////////////////////////////////////////////////
/// @class Mod2PropertyTest
/// @brief Random matrices across shapes and densities, including rank-deficient and empty ones.
////////////////////////////////////////////////////////////
class Mod2PropertyTest : public ::testing::TestWithParam<std::tuple<Eigen::Index, Eigen::Index, double>> {};

TEST_P(Mod2PropertyTest, IdentitiesHold) {
  const auto [rows, columns, density] = GetParam();
  std::mt19937_64 engine(static_cast<std::uint64_t>(rows * 1000 + columns) ^ static_cast<std::uint64_t>(density * 97));
  for (int trial = 0; trial < 10; ++trial) {
    const Mod2::Matrix matrix = RandomMatrix(rows, columns, density, engine);
    const std::size_t rank = Mod2::Rank(matrix);

    // Row echelon transform and rank of the transpose.
    for (const bool full : {false, true}) {
      const auto echelon = Mod2::RowEchelon(matrix, full);
      EXPECT_TRUE(SameMatrix(Mod2::Multiply(echelon.transform, matrix), echelon.echelon));
      EXPECT_EQ(Mod2::Rank(echelon.transform), static_cast<std::size_t>(rows));
    }
    EXPECT_EQ(Mod2::Rank(Mod2::Matrix(matrix.transpose())), rank);

    // Rank-nullity, and the kernel is an independent set annihilated by the matrix.
    const Mod2::Matrix kernel = Mod2::Nullspace(matrix);
    EXPECT_EQ(rank + static_cast<std::size_t>(kernel.rows()), static_cast<std::size_t>(columns));
    if (kernel.rows() > 0 && rows > 0) {
      EXPECT_TRUE(IsZero(Mod2::Multiply(matrix, kernel.transpose())));
    }
    EXPECT_EQ(Mod2::Rank(kernel), static_cast<std::size_t>(kernel.rows()));

    // The reduced form is R * M * Q = [I A; 0 0] and is a fixed point of reduction.
    const auto reduced = Mod2::ReducedRowEchelon(matrix);
    EXPECT_EQ(reduced.rank, rank);
    EXPECT_TRUE(SameMatrix(
        Mod2::Multiply(Mod2::Multiply(reduced.rowTransform, matrix), reduced.columnTransform), reduced.reduced));
    EXPECT_TRUE(SameMatrix(reduced.reduced.topLeftCorner(rank, rank), Mod2::Identity(rank)));
    EXPECT_TRUE(IsZero(reduced.reduced.bottomRows(rows - static_cast<Eigen::Index>(rank))));
    EXPECT_TRUE(SameMatrix(Mod2::ReducedRowEchelon(reduced.reduced).reduced, reduced.reduced));

    // A row basis plus its complement spans the whole space.
    const Mod2::Matrix basis = Mod2::RowBasis(matrix);
    const Mod2::Matrix complement = Mod2::RowComplementBasis(matrix);
    EXPECT_EQ(static_cast<std::size_t>(basis.rows()), rank);
    EXPECT_EQ(Mod2::Rank(Mod2::VStack(basis, complement)), static_cast<std::size_t>(columns));
    EXPECT_EQ(basis.rows() + complement.rows(), columns);

    // PLU reproduces the matrix, solves consistent systems and rejects inconsistent ones.
    const Mod2::PluDecomposition plu(matrix);
    EXPECT_EQ(plu.Rank(), rank);
    EXPECT_TRUE(SameMatrix(Mod2::Multiply(Mod2::Multiply(plu.P(), plu.L()), plu.U()), matrix));
    const Mod2::Vector y = Mod2::Multiply(matrix, RandomVector(columns, engine));
    EXPECT_TRUE(plu.InImage(y));
    EXPECT_TRUE(SameMatrix(Mod2::Multiply(matrix, plu.LuSolve(y)), y));
    if (rank < static_cast<std::size_t>(rows)) {
      // A vector orthogonal to the image cannot be in it once it has a nonzero inner product with itself.
      const Mod2::Matrix leftKernel = Mod2::Nullspace(Mod2::Matrix(matrix.transpose()));
      for (Eigen::Index row = 0; row < leftKernel.rows(); ++row) {
        const Mod2::Vector candidate = leftKernel.row(row).transpose();
        if (candidate.cast<int>().sum() % 2 == 1) {
          EXPECT_FALSE(plu.InImage(candidate));
          EXPECT_THROW(plu.LuSolve(candidate), std::invalid_argument);
        }
      }
    }
  }
}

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

TEST(Mod2PropertyInverseTest, InverseOfRandomInvertibleMatrices) {
  std::mt19937_64 engine(3);
  int checked = 0;
  while (checked < 20) {
    const Mod2::Matrix matrix = RandomMatrix(16, 16, 0.5, engine);
    if (Mod2::Rank(matrix) != 16U) {
      EXPECT_THROW(Mod2::Inverse(matrix), std::invalid_argument);
      continue;
    }
    const Mod2::Matrix inverse = Mod2::Inverse(matrix);
    EXPECT_TRUE(SameMatrix(Mod2::Multiply(inverse, matrix), Mod2::Identity(16)));
    EXPECT_TRUE(SameMatrix(Mod2::Multiply(matrix, inverse), Mod2::Identity(16)));
    ++checked;
  }
}

TEST(Mod2PropertyInverseTest, DistanceEstimateNeverBeatsExactDistance) {
  std::mt19937_64 engine(9);
  for (int trial = 0; trial < 10; ++trial) {
    const Mod2::Matrix pcm = RandomMatrix(6, 14, 0.4, engine);
    const int exact = Mod2::ComputeExactCodeDistance(pcm);
    const auto estimate = Mod2::EstimateCodeDistance(pcm, 0.0, 5, static_cast<std::uint64_t>(trial));
    EXPECT_GE(estimate.minDistance, exact);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Helpers and input validation.
// ---------------------------------------------------------------------------------------------------------------

TEST(Mod2HelperTest, RowAdjacencyRoundTrip) {
  const Mod2::Matrix matrix = Random6x9Matrix();
  const Mod2::RowAdjacency adjacency = Mod2::ToRowAdjacency(matrix);
  EXPECT_EQ(adjacency[1], (std::vector<std::size_t>{2, 3, 6, 8}));
  EXPECT_TRUE(SameMatrix(Mod2::FromRowAdjacency(6, 9, adjacency), matrix));
  EXPECT_TRUE(SameMatrix(Mod2::FromRowAdjacency(1, 3, {{0, 0, 2}}), MakeMatrix({{0, 0, 1}})));
  EXPECT_THROW(Mod2::FromRowAdjacency(1, 3, {{3}}), std::out_of_range);
  EXPECT_THROW(Mod2::FromRowAdjacency(2, 3, {{0}}), std::invalid_argument);
}

TEST(Mod2HelperTest, StackingAndMultiplication) {
  const Mod2::Matrix a = MakeMatrix({{1, 0}, {1, 1}});
  EXPECT_TRUE(SameMatrix(Mod2::HStack(a, Mod2::Identity(2)), MakeMatrix({{1, 0, 1, 0}, {1, 1, 0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2::VStack(a, Mod2::Identity(2)), MakeMatrix({{1, 0}, {1, 1}, {1, 0}, {0, 1}})));
  EXPECT_TRUE(SameMatrix(Mod2::Multiply(a, a), MakeMatrix({{1, 0}, {0, 1}})));
  Mod2::Matrix rows = a;
  Mod2::AddRowInto(rows, 0, 1);
  EXPECT_TRUE(SameMatrix(rows, MakeMatrix({{1, 0}, {0, 1}})));
  EXPECT_THROW(Mod2::Multiply(a, Mod2::Identity(3)), std::invalid_argument);
  EXPECT_THROW(Mod2::HStack(a, Mod2::Identity(3)), std::invalid_argument);
  EXPECT_THROW(Mod2::VStack(a, Mod2::Identity(3)), std::invalid_argument);
}

TEST(Mod2HelperTest, RejectsNonBinaryInput) {
  Mod2::Matrix bad = Mod2::Identity(3);
  bad(1, 2) = 2;
  EXPECT_THROW(Mod2::Rank(bad), std::invalid_argument);
  EXPECT_THROW(Mod2::Nullspace(bad), std::invalid_argument);
  EXPECT_THROW(Mod2::PluDecomposition{bad}, std::invalid_argument);
  const Mod2::PluDecomposition plu(Mod2::Identity(3));
  Mod2::Vector y = Mod2::Vector::Zero(3);
  y(0) = 2;
  EXPECT_THROW(plu.LuSolve(y), std::invalid_argument);
  EXPECT_THROW(plu.LuSolve(Mod2::Vector::Zero(2)), std::invalid_argument);
}

TEST(Mod2HelperTest, RejectsUnsupportedSizes) {
  EXPECT_THROW(Mod2::RowSpan(Mod2::Matrix::Zero(21, 2)), std::length_error);
  EXPECT_THROW(Mod2::Inverse(MakeMatrix({{1, 1, 0}, {0, 1, 1}})), std::invalid_argument);
  EXPECT_THROW(Mod2::EstimateCodeDistance(HammingCode(3), -1.0), std::invalid_argument);
}

TEST(Mod2HelperTest, HandlesEmptyMatrices) {
  EXPECT_EQ(Mod2::Rank(Mod2::Matrix(0, 4)), 0U);
  EXPECT_TRUE(SameMatrix(Mod2::Nullspace(Mod2::Matrix(0, 4)), Mod2::Identity(4)));
  EXPECT_EQ(Mod2::Nullspace(Mod2::Matrix(3, 0)).rows(), 0);
  EXPECT_TRUE(SameMatrix(Mod2::RowComplementBasis(Mod2::Matrix(0, 3)), Mod2::Identity(3)));
}
