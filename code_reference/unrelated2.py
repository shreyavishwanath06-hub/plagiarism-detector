def count_even(nums):
    count = 0
    for x in nums:
        if x % 2 == 0:
            count += 1
    return count


def main():
    data = [1, 2, 3, 4, 5, 6]
    result = count_even(data)
    print("Number of even values:", result)


if __name__ == "__main__":
    main()
