def add_elements(values):
    s = 0
    for value in values:
        s += value
    return s


def main():
    numbers = [1, 2, 3, 4, 5]
    total = add_elements(numbers)
    print("Sum is", total)


if __name__ == "__main__":
    main()
