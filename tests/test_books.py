import unittest

from openparlay.tools import EXCHANGE_BOOKS, EXCHANGE_COMMISSION, US_BOOKS, prep


class BookTests(unittest.TestCase):
    def test_keys_and_rates(self):
        for keys in (US_BOOKS, EXCHANGE_BOOKS):
            self.assertEqual(len(keys), len(set(keys)))
            for key in keys:
                self.assertRegex(key, r"^[a-z0-9_]+$")
        self.assertEqual(EXCHANGE_BOOKS, tuple(EXCHANGE_COMMISSION))
        for rate in EXCHANGE_COMMISSION.values():
            self.assertTrue(0 <= rate <= .15)

    def test_prep_nets_each_exchange(self):
        for key, rate in EXCHANGE_COMMISSION.items():
            with self.subTest(key=key):
                events = [{"bookmakers": [{"key": key, "markets": [
                    {"outcomes": [{"price": 3.0}]}
                ]}]}]
                result = prep(events)
                self.assertAlmostEqual(result[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"],
                                       1 + 2 * (1 - rate))
                self.assertEqual(events[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"], 3.0)


if __name__ == "__main__":
    unittest.main()
