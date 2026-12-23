"""The faster versions of the augmentation steps give the values of the plain ones."""

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import polars as pl

from mlBridge import dds_ddss, mlBridgeAugmentLib as augment_lib, mlBridgeEloLib
from mlBridge.mlBridgeLib import ContractToScores

PBN = "N:AKQ2.KQ5.A32.KQ2 J987.A98.K54.A54 T6.T76.Q876.J876 543.J432.JT9.T93"
OTHER = "N:543.J432.JT9.T93 AKQ2.KQ5.A32.KQ2 J987.A98.K54.A54 T6.T76.Q876.J876"


class ExpectedValueTests(unittest.TestCase):
    def test_sums_without_the_stored_products(self) -> None:
        rng = np.random.default_rng(1)
        probs = {}
        for pair in ("NS", "EW"):
            for declarer in "NESW":
                for strain in "CDHSN":
                    counts = rng.multinomial(40, np.full(14, 1 / 14), size=50) / 40
                    for i in range(14):
                        probs[f"Probs_{pair}_{declarer}_{strain}_{i}"] = pl.Series(counts[:, i], dtype=pl.Float32)
        frame = pl.DataFrame(probs).with_columns(pl.exclude("x").shift(3))  # three rows of nulls
        _, _, scores = augment_lib.precompute_contract_score_tables()
        out = augment_lib.add_single_dummy_expected_values(frame, scores, keep_products=False)
        kept = augment_lib.add_single_dummy_expected_values(frame, scores)
        by_vul = augment_lib.expand_scores_by_vulnerability(scores)
        self.assertEqual(out.columns[: frame.width], frame.columns)
        self.assertEqual(len(out.columns) - frame.width, 280)
        for name in ("EV_NS_N_S_4_NV", "EV_EW_W_N_7_V", "EV_EW_E_C_1_NV"):
            _, pair, declarer, strain, level, vul = name.split("_")
            terms = frame.select(
                pl.col(f"Probs_{pair}_{declarer}_{strain}_{i}").mul(score).alias(f"t{i}")
                for i, score in enumerate(by_vul[f"Score_{level}{strain}_{vul}"]))
            expected = terms.select(pl.sum_horizontal(pl.col("^t.*$"))).to_series()
            self.assertEqual(out.schema[name], pl.Float32)
            self.assertEqual(out[name].to_list(), expected.to_list())
        # By default the products stay: the FFBridge archive refuses a frame without them.
        self.assertEqual(len(kept.columns) - frame.width, 280 + 3920)
        self.assertEqual(kept.columns[-280:], out.columns[-280:])
        self.assertTrue(kept.select(out.columns).equals(out))
        name = f"EV_NS_N_S_4_NV_10_{by_vul['Score_4S_NV'][10]}"
        self.assertTrue(kept[name].equals((frame["Probs_NS_N_S_10"] * by_vul["Score_4S_NV"][10]).alias(name), null_equal=True))


class ContractResultTests(unittest.TestCase):
    def frame(self) -> pl.DataFrame:
        rows = []
        for level in (1, 3, 4, 7):
            for suit in "SHDCN":
                for dbl in ("", "X", "XX"):
                    for vul in range(4):
                        for declarer in "NESW":
                            rows.append((level, suit, dbl, vul, declarer))
        frame = pl.DataFrame(rows, schema={"BidLvl": pl.UInt8, "BidSuit": pl.String, "Dbl": pl.String,
                                           "iVul": pl.UInt8, "Declarer_Direction": pl.String}, orient="row")
        lists = ContractToScores(frame, cache={})
        frame = frame.with_columns(
            pl.Series("Score_NS", [x[i % 14] for i, x in enumerate(lists)], dtype=pl.Int16),
            pl.Series("tricks", [i % 14 for i in range(len(lists))]))
        passed = frame.head(1).with_columns(pl.lit(None).cast(frame.schema[c]).alias(c) for c in ("BidLvl", "BidSuit", "Dbl", "Declarer_Direction"))
        adjusted = frame.head(1).with_columns(pl.lit(7, dtype=pl.Int16).alias("Score_NS"))
        missing = frame.head(1).with_columns(pl.lit(None, dtype=pl.Int16).alias("Score_NS"))
        return pl.concat([passed.with_columns(pl.lit(0, dtype=pl.Int16).alias("Score_NS")), frame, adjusted, missing])

    def test_every_score_finds_its_trick_count(self) -> None:
        frame = self.frame()
        out = augment_lib.compute_contract_result(frame)
        self.assertEqual(out.columns, [*frame.columns, "scores_l", "Result"])
        self.assertEqual(out.schema["Result"], pl.Int8)
        self.assertTrue(out.select(frame.columns).equals(frame))
        played = out.slice(1, out.height - 3)
        self.assertEqual(played["Result"].to_list(), (played["tricks"] - played["BidLvl"].cast(pl.Int64) - 6).to_list())
        self.assertEqual([out["Result"][i] for i in (0, -2, -1)], [None] * 3)  # passed out, adjusted, no score
        self.assertEqual(out["scores_l"].to_list(), [list(x) for x in ContractToScores(frame, cache={})])

    def test_a_result_that_is_there_already_is_checked(self) -> None:
        frame = augment_lib.compute_contract_result(self.frame()).drop("scores_l")
        self.assertIn("Result2", augment_lib.compute_contract_result(frame).columns)
        with self.assertRaises(AssertionError):
            augment_lib.compute_contract_result(frame.with_columns(pl.col("Result") + 1))


@unittest.skipUnless(dds_ddss.DDSS_AVAILABLE, "ddss DLL not available")
class LeadCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = pathlib.Path(tmp.name) / "leads"
        self.frame = pl.DataFrame({
            "PBN": [PBN, PBN, PBN, OTHER, PBN, PBN],
            "BidSuit": ["N", "N", "H", "S", None, "N"],
            "Declarer_Direction": ["S", "S", "N", "E", "S", "S"],
            "Lead": ["D10", "HJ", "C5", "SA", "DJ", "SA"],
        })

    def test_solved_positions_are_kept_and_give_the_same_costs(self) -> None:
        plain = augment_lib.add_dd_lead_cost(self.frame)
        solve = dds_ddss.solve_opening_leads
        for (pbn, strain, declarer, lead), cost in zip(self.frame.rows(), plain["DD_Lead_Cost"]):
            leader = {"N": "E", "E": "S", "S": "W", "W": "N"}[declarer]
            tricks = solve([(pbn, strain, leader)])[0] if strain else {}
            card = lead.replace("10", "T")
            self.assertEqual(cost, max(tricks.values()) - tricks[card] if card in tricks else None)
        cache = augment_lib.DDLeadCache(self.directory)
        self.assertTrue(augment_lib.add_dd_lead_cost(self.frame, cache).equals(plain))
        cache.flush()
        cache.flush()  # nothing new: no second part
        self.assertEqual(len(list(self.directory.iterdir())), 1)
        with mock.patch.object(dds_ddss, "solve_opening_leads", side_effect=AssertionError("solved again")):
            self.assertTrue(augment_lib.add_dd_lead_cost(self.frame, cache).equals(plain))
            again = augment_lib.DDLeadCache(self.directory)
            self.assertTrue(augment_lib.add_dd_lead_cost(self.frame, again).equals(plain))
            # Entries of another version are not read.
            with mock.patch.object(augment_lib.DDLeadCache, "_VERSION", 2), self.assertRaises(AssertionError):
                augment_lib.add_dd_lead_cost(self.frame, augment_lib.DDLeadCache(self.directory))

    def test_only_new_positions_are_solved(self) -> None:
        cache = augment_lib.DDLeadCache()
        augment_lib.add_dd_lead_cost(self.frame.head(2), cache)
        with mock.patch.object(dds_ddss, "solve_opening_leads", wraps=dds_ddss.solve_opening_leads) as solve:
            augment_lib.add_dd_lead_cost(self.frame, cache)
        solved = [position for call in solve.call_args_list for position in call.args[0]]
        self.assertEqual(sorted(solved), sorted([(PBN, "H", "E"), (OTHER, "S", "S")]))

    def test_no_leads_at_all(self) -> None:
        out = augment_lib.add_dd_lead_cost(self.frame.with_columns(pl.lit(None, dtype=pl.String).alias("Lead")))
        self.assertEqual(out["DD_Lead_Cost"].null_count(), self.frame.height)
        out = out.with_columns(pl.lit(3).alias("BidLvl"), pl.lit(8).alias("DD_Tricks"))
        out = augment_lib.add_sd_lead_score(out, augment_lib.SDLeadCache(samples=4))
        self.assertEqual(out["SD_Lead_Cost"].null_count(), self.frame.height)

    def test_single_dummy_scores_equal_the_plain_loop(self) -> None:
        samples = 9
        frame = augment_lib.add_dd_lead_cost(self.frame).with_columns(
            pl.Series("BidLvl", [3, 1, 4, 2, None, 3], dtype=pl.UInt8), pl.lit(9, dtype=pl.UInt8).alias("DD_Tricks"))
        cache = augment_lib.SDLeadCache(samples=samples)
        out = augment_lib.add_sd_lead_score(frame, cache)
        self.assertEqual(out.columns, [*frame.columns, *(f"SD_Lead_{x}" for x in (
            "Best_Card", "Rank", "Tricks", "Best_Tricks", "Set_Pct", "Best_Set_Pct", "Cost", "Set_Cost", "Luck", "Samples", "Is_Best"))])
        for row in out.iter_rows(named=True):
            if row["DD_Lead_Cost"] is None:
                self.assertIsNone(row["SD_Lead_Rank"])
                continue
            leader = {"N": "E", "E": "S", "S": "W", "W": "N"}[row["Declarer_Direction"]]
            blob = cache.get((row["PBN"], row["BidSuit"], leader))
            tricks = np.frombuffer(blob, dtype=np.uint8).reshape(samples, 13)
            cards = [augment_lib._CARD_TEXT[c] for c in sorted(augment_lib._pbn_hands(row["PBN"])["NESW".index(leader)])]
            i, means = cards.index(row["Lead"].replace("10", "T")), tricks.mean(axis=0)
            sets = (tricks >= 8 - row["BidLvl"]).mean(axis=0)
            self.assertEqual(row["SD_Lead_Tricks"], float(np.float32(means[i])))
            self.assertEqual(row["SD_Lead_Best_Tricks"], float(np.float32(means.max())))
            self.assertEqual(row["SD_Lead_Best_Card"], cards[int(np.argmax(means))])
            self.assertEqual(row["SD_Lead_Rank"], 1 + int((means > means[i] + 1e-9).sum()))
            self.assertEqual(row["SD_Lead_Set_Pct"], float(np.float32(sets[i])))
            self.assertEqual(row["SD_Lead_Best_Set_Pct"], float(np.float32(sets.max())))

    def test_hands_as_arrays(self) -> None:
        held = augment_lib._hands_held([PBN, OTHER])
        for i, pbn in enumerate((PBN, OTHER)):
            for seat, cards in enumerate(augment_lib._pbn_hands(pbn)):
                self.assertEqual(np.nonzero(held[i, seat])[0].tolist(), sorted(cards))
        for bad in (PBN[2:], PBN.replace("N:", "E:"), PBN.replace("AKQ2", "AKQ3"), PBN.replace("AKQ2.K", "AKQ2K."),
                    PBN.replace(" J987", ".J987"), PBN[:-1], PBN.replace("AKQ2", "AKQx")):
            with self.subTest(bad), self.assertRaises(ValueError):
                augment_lib._hands_held([PBN, bad])


class CacheUpdateTests(unittest.TestCase):
    def test_new_dealer_or_vul_copies_the_deal_it_belongs_to(self) -> None:
        base = {"PBN": ["a", "a", "b", "c"], "Dealer": ["N", "E", "N", "N"], "Vul": ["None"] * 4}
        cache = augment_lib.AllHandRecordAugmentations(pl.DataFrame({"PBN": ["x"]})).hrs_cache_df
        cache = pl.DataFrame({**base, "DD_N_S": [1, 1, 2, 3], "Probs_Trials": [40, 40, 41, 42]}).select(
            pl.col(c).cast(cache.schema[c]) if c in (*base, "DD_N_S", "Probs_Trials") else pl.lit(None, dtype=cache.schema[c]).alias(c)
            for c in cache.columns)
        new = pl.DataFrame({"PBN": ["c", "d"], "Dealer": ["S", "S"], "Vul": ["Both", "Both"], "ParScore": pl.Series([110, 120], dtype=pl.Int16)})
        out = augment_lib.update_hand_records_cache(cache, new)
        self.assertTrue(out.head(4).equals(cache))
        added = {r["PBN"]: r for r in out.tail(-4).iter_rows(named=True)}
        self.assertEqual(sorted(added), ["c", "d"])
        self.assertEqual((added["c"]["Dealer"], added["c"]["DD_N_S"], added["c"]["Probs_Trials"], added["c"]["ParScore"]), ("S", 3, 42, 110))
        self.assertEqual((added["d"]["DD_N_S"], added["d"]["Probs_Trials"], added["d"]["ParScore"]), (None, None, 120))


class RatingModuleTests(unittest.TestCase):
    def test_the_old_names_still_work(self) -> None:
        for name in ("compute_matchpoint_elo_ratings", "compute_pair_matchpoint_elo_ratings", "compute_player_matchpoint_elo_ratings",
                     "compute_event_start_end_elo_columns", "pair_key_expr", "EVENT_MP_LIMIT_K_SCALE", "EVENT_MP_LIMIT_K_SCALE_DEFAULT"):
            self.assertIs(getattr(augment_lib, name), getattr(mlBridgeEloLib, name))


if __name__ == "__main__":
    unittest.main()
