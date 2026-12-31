import unittest
from experiments.final_research_evaluation import rule_predict, distort


class RuleBaselineTest(unittest.TestCase):
    def test_two_faults(self):
        t = {"inventory": {"avg_latency_s": 0.31}, "payment": {"avg_latency_s": 0.001}}
        o = {"order": {"downstream_outcomes": {"inventory": {"responses_received": 60, "http_5xx": 0},
                                               "payment": {"responses_received": 60, "http_5xx": 60}}}}
        self.assertEqual(rule_predict(t,o), {"cause_inventory_latency","cause_payment_error"})

    def test_partial_error_and_timeout(self):
        o = {"order": {"downstream_outcomes": {"inventory": {"responses_received": 60,"http_5xx": 2},
                                               "payment": {"client_timeouts": 1}}}}
        self.assertEqual(rule_predict({},o), {"cause_inventory_intermittent_error","cause_payment_latency"})

    def test_unobserved_is_not_error(self):
        self.assertEqual(rule_predict({"payment": {"avg_latency_s": None}}, {}), set())

    def test_mask_is_nonmutating(self):
        rows = [{"telemetry":{"payment":{"avg_latency_s":1,"request_count":60,"error_ratio":0}},
                 "request_outcomes":{"order":{"downstream_outcomes":{"payment":{"attempted":60}}}}}]
        result = distort(rows,"both")
        self.assertEqual(rows[0]["telemetry"]["payment"]["avg_latency_s"],1)
        self.assertIsNone(result[0]["telemetry"]["payment"]["avg_latency_s"])
        self.assertNotIn("downstream_outcomes",result[0]["request_outcomes"]["order"])
        self.assertEqual(result[0]["telemetry"]["payment"]["error_ratio"],0)


if __name__ == "__main__":
    unittest.main()
