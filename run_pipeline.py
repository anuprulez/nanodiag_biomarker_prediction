#!/usr/bin/env python3
"""Run repository-wide publication stages."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('publish',),
                        help='Export source data for the main and supplementary figures')
    parser.parse_args()

    from post_evaluation_support.publish_figures import main as publish
    publish()


if __name__ == '__main__':
    main()
