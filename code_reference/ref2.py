def sum_list(nums):
    total = 0
    for x in nums:
        total += x
    return total


def main():
    data = [1, 2, 3, 4, 5]
    result = sum_list(data)
    print("Sum is", result)


if __name__ == "__main__":
    main()
