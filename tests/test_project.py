import unittest

import pandas as pd

from src.config import DATA
from src.evaluate import split
from src.generate_data import generate
from src.preprocessing import clean_events, interaction_strength, load
from src.recommender import Recommender


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA / "events.csv").exists():
            generate()
        cls.raw, cls.events, cls.products, cls.inventory = load()
        cls.model = Recommender(cls.events, cls.products, cls.inventory)

    def test_cleaning(self):
        self.assertTrue(self.events["event_id"].is_unique)
        self.assertFalse(self.events["customer_id"].isna().any())
        self.assertLessEqual(set(self.events["channel"]), {"web", "mobile_app", "store", "social"})

    def test_returned_item_is_not_a_positive_signal(self):
        df = pd.DataFrame({"customer_id": ["a", "a"], "product_id": ["p", "p"],
                           "event_type": ["PURCHASE", "RETURN"]})
        self.assertTrue(interaction_strength(df).empty)

    def test_only_available_products(self):
        for c in self.model.customers[:50]:
            for mode in ("pickup", "delivery"):
                recs = self.model.recommend(c, "store_02", mode)
                self.assertTrue(all(r["stock"] > 0 for r in recs))

    def test_stock_update_removes_product(self):
        model = Recommender(self.events, self.products, self.inventory)
        c = model.customers[0]
        top = model.recommend(c, "store_01", "pickup")[0]["product_id"]
        model.update_stock(top, "store_01", -10**6)
        self.assertNotIn(top, [r["product_id"] for r in model.recommend(c, "store_01", "pickup")])

    def test_new_customer_gets_fallback(self):
        self.assertEqual(len(self.model.recommend("cust_new")), 5)

    def test_split_respects_time(self):
        train, valid, test = split(self.events)
        self.assertLessEqual(train["event_time"].max(), valid["event_time"].min())
        self.assertLessEqual(valid["event_time"].max(), test["event_time"].min())


if __name__ == "__main__":
    unittest.main()
